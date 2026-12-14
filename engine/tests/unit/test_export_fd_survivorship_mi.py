"""Unit and Hypothesis property tests for Medoid-First Unary-FD MPD survivorship and Rubin's Rules pooling."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

from tests.conftest import capped_examples

if TYPE_CHECKING:
    from collections.abc import Mapping

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fused_engine.export import pool_rubin_rules, resolve_golden_record_fd_mpd


def test_imputation_beta_and_student_t_exact_branches() -> None:
    """Verify exact numerical precision & boundary branches for _betacf, _reg_inc_beta, _student_t_two_sided_tail, _student_t_975."""
    from fused_engine.export import imputation as imp_mod

    assert imp_mod._reg_inc_beta(2.0, 3.0, 0.0) == 0.0
    assert imp_mod._reg_inc_beta(2.0, 3.0, -0.2) == 0.0
    assert imp_mod._reg_inc_beta(2.0, 3.0, 1.0) == 1.0
    assert imp_mod._reg_inc_beta(2.0, 3.0, 1.2) == 1.0
    assert imp_mod._reg_inc_beta(2.0, 4.0, 0.3) == pytest.approx(0.47178, abs=1e-13)
    assert imp_mod._reg_inc_beta(2.0, 4.0, 0.6) == pytest.approx(0.91296, abs=1e-13)
    assert imp_mod._reg_inc_beta(0.5, 0.5, 0.25) == pytest.approx(1.0 / 3.0, abs=1e-13)
    assert imp_mod._reg_inc_beta(0.5, 0.5, 0.5) == pytest.approx(0.5, abs=1e-13)
    assert imp_mod._reg_inc_beta(0.5, 0.5, 0.75) == pytest.approx(2.0 / 3.0, abs=1e-13)
    assert imp_mod._reg_inc_beta(200.0, 2.0, 0.995) == pytest.approx((0.995**200) * (1.0 + 200.0 * 0.005), rel=1e-12)
    assert math.isfinite(imp_mod._betacf(2.0, 3.0, 0.6))

    assert imp_mod._student_t_two_sided_tail(2.0, 0.0) == 1.0
    assert imp_mod._student_t_two_sided_tail(2.0, -1.5) == 1.0
    assert imp_mod._student_t_two_sided_tail(2.0, 2.0) == pytest.approx(1.0 - 2.0 / math.sqrt(6.0), abs=1e-13)
    assert imp_mod._student_t_two_sided_tail(10.0, 2e6) == pytest.approx(
        imp_mod._reg_inc_beta(5.0, 0.5, 10.0 / (10.0 + 4e12)), abs=1e-14
    )
    assert imp_mod._student_t_two_sided_tail(1e-200, 1e100) > 0.0
    asym = imp_mod._student_t_two_sided_tail(0.01, 1e7)
    exp_asym = math.exp(
        math.lgamma(0.505)
        - math.lgamma(1.005)
        - 0.5 * math.log(math.pi)
        + 0.005 * (math.log(0.01) - 2.0 * math.log(1e7) - math.log1p(0.01 / 1e14))
    )
    assert asym == pytest.approx(exp_asym, rel=1e-13)
    assert imp_mod._student_t_two_sided_tail(1e-4, 1e12) < 1.0

    assert imp_mod._student_t_975(None) == imp_mod._Z_975
    assert imp_mod._student_t_975(float("inf")) == imp_mod._Z_975
    assert imp_mod._student_t_975(1e7) == imp_mod._Z_975
    assert imp_mod._student_t_975(9.99e6) > imp_mod._Z_975
    assert imp_mod._student_t_975(2.0) == pytest.approx(4.302652729911, rel=1e-9)
    assert imp_mod._student_t_975(1e-100) == imp_mod._T_CRIT_MAX
    for bad_df in (0.0, -0.5):
        with pytest.raises(ValueError, match="df"):
            imp_mod._student_t_975(bad_df)


def test_imputation_barnard_rubin_all_branches_exact() -> None:
    """Verify exact Barnard-Rubin df, r_m, fmi, and CI arithmetic across all boundary cases."""
    from fused_engine.export import imputation as imp_mod

    # 1. df_com=None, b_var > 0 (both >1 and <1), u_bar > 0
    r1_small = pool_rubin_rules([0.0, 1.0], [0.5, 0.5])
    assert r1_small["b_var"] == pytest.approx(0.5)
    assert r1_small["df"] == pytest.approx(25.0 / 9.0, rel=1e-12)
    r1 = pool_rubin_rules([1.0, 3.0], [0.5, 0.5])
    df1 = 49.0 / 36.0
    assert r1["df"] == pytest.approx(df1, rel=1e-12)
    assert r1["r_m"] == pytest.approx(6.0, rel=1e-12)
    lam1 = 3.0 / 3.5
    assert r1["fmi"] == pytest.approx(lam1 + (2.0 * (1.0 - lam1)) / (df1 + 3.0), rel=1e-12)
    hw1 = imp_mod._student_t_975(df1) * math.sqrt(3.5)
    assert r1["ci_95_low"] == pytest.approx(2.0 - hw1, rel=1e-12)
    assert r1["ci_95_high"] == pytest.approx(2.0 + hw1, rel=1e-12)

    # 1b. df_com=None, overflow in df_old -> df is None, fmi == lam
    r_ovf_none = pool_rubin_rules([0.0, 1e-160], [1e4, 1e4])
    assert r_ovf_none["df"] is None
    assert r_ovf_none["fmi"] == pytest.approx(0.0, abs=1e-12)

    # 2. df_com=10.0, b_var > 0, u_bar > 0
    r2 = pool_rubin_rules([1.0, 3.0], [0.5, 0.5], df_com=10.0)
    nu_obs = (11.0 / 13.0) * 10.0 * (1.0 - 6.0 / 7.0)
    df2 = 1.0 / (36.0 / 49.0 + 1.0 / nu_obs)
    assert r2["df"] == pytest.approx(df2, rel=1e-12)
    assert r2["fmi"] == pytest.approx(lam1 + (2.0 * (1.0 - lam1)) / (df2 + 3.0), rel=1e-12)

    # 3. df_com=10.0, b_var == 0 with u_bar > 0 and with u_bar == 0
    r_zb = pool_rubin_rules([2.0, 2.0], [0.25, 0.25], df_com=10.0)
    df_zb = (11.0 / 13.0) * 10.0
    assert r_zb["df"] == pytest.approx(df_zb, rel=1e-12)
    assert r_zb["r_m"] == 0.0
    assert r_zb["fmi"] == pytest.approx(2.0 / (df_zb + 3.0), rel=1e-12)

    r_zt = pool_rubin_rules([2.0, 2.0], [0.0, 0.0], df_com=10.0)
    assert r_zt["t_var"] == 0.0
    assert r_zt["r_m"] == 0.0
    assert r_zt["fmi"] == 0.0
    assert r_zt["ci_95_low"] == 2.0
    assert r_zt["ci_95_high"] == 2.0

    # 4. u_bar == 0, b_var > 0 -> nu_obs == 0 -> min(df_old, df_com)
    r_zw_lo = pool_rubin_rules([1.0, 3.0], [0.0, 0.0], df_com=10.0)
    assert r_zw_lo["df"] == pytest.approx(1.0)
    assert r_zw_lo["r_m"] is None
    assert r_zw_lo["fmi"] == pytest.approx(1.0)

    r_zw_hi = pool_rubin_rules([float(i) for i in range(20)], [0.0] * 20, df_com=5.0)
    assert r_zw_hi["df"] == pytest.approx(5.0)

    # 5. Overflow in df_old with finite df_com falls back to nu_obs
    r_ovf = pool_rubin_rules([0.0, 1e-160], [1e4, 1e4], df_com=10.0)
    assert r_ovf["df"] == pytest.approx(df_zb, rel=1e-12)
    assert r_ovf["r_m"] == pytest.approx(0.0, abs=1e-12)


def test_resolve_golden_record_preserves_clean_fd_valid_medoid() -> None:
    # Arrange
    columns = ("postcode", "city", "region")
    records: list[dict[str, str | None]] = [
        {"postcode": "10001", "city": "New York", "region": "NY"},
        {"postcode": "10001", "city": "New York", "region": None},
        {"postcode": "90210", "city": "Beverly Hills", "region": "CA"},
    ]
    valid_fd_tuples = [("10001", "New York", "NY"), ("90210", "Beverly Hills", "CA")]

    # Act
    golden = resolve_golden_record_fd_mpd(records, columns, valid_fd_tuples=valid_fd_tuples)

    # Assert
    assert golden == {"postcode": "10001", "city": "New York", "region": "NY"}


def test_resolve_golden_record_prevents_franken_record_on_postcode_city_region() -> None:
    # Arrange: column-wise majority voting would emit invalid ("10001", "New York", "CA").
    columns = ("postcode", "city", "region")
    records: list[dict[str, str | None]] = [
        {"postcode": "10001", "city": "New York", "region": "CA"},
        {"postcode": "10001", "city": "Brooklyn", "region": "NY"},
        {"postcode": "90210", "city": "New York", "region": "CA"},
    ]
    valid_fd_tuples = [("10001", "New York", "NY"), ("90210", "Beverly Hills", "CA")]

    # Act
    golden = resolve_golden_record_fd_mpd(records, columns, valid_fd_tuples=valid_fd_tuples)

    # Assert
    assert tuple(golden[c] for c in columns) in valid_fd_tuples
    assert golden == {"postcode": "10001", "city": "New York", "region": "NY"}


def test_resolve_golden_record_repairs_medoid_with_null_using_fd_mpd() -> None:
    # Arrange
    columns = ("postcode", "city", "region")
    records: list[dict[str, str | None]] = [
        {"postcode": "90210", "city": "Beverly Hills", "region": None},
        {"postcode": "90210", "city": "Beverly Hills", "region": None},
        {"postcode": "10001", "city": "New York", "region": "NY"},
    ]
    valid_fd_tuples = [("10001", "New York", "NY"), ("90210", "Beverly Hills", "CA")]

    # Act
    golden = resolve_golden_record_fd_mpd(records, columns, valid_fd_tuples=valid_fd_tuples)

    # Assert
    assert golden == {"postcode": "90210", "city": "Beverly Hills", "region": "CA"}


def test_resolve_golden_record_null_fill_fallback_without_fds() -> None:
    # Arrange: first three records share ("10001", "New York") so the medoid has region=None.
    columns = ("postcode", "city", "region", "country")
    records: list[dict[str, str | None]] = [
        {"postcode": "10001", "city": "New York", "region": None, "country": None},
        {"postcode": "10001", "city": "New York", "region": None, "country": None},
        {"postcode": "10001", "city": "New York", "region": None, "country": None},
        {"postcode": "10001", "city": "Albany", "region": "NY", "country": None},
        {"postcode": "90210", "city": "Beverly Hills", "region": "NY", "country": None},
        {"postcode": "90210", "city": "Los Angeles", "region": "CA", "country": None},
    ]

    # Act
    golden = resolve_golden_record_fd_mpd(records, columns, valid_fd_tuples=None)

    # Assert
    assert golden == {"postcode": "10001", "city": "New York", "region": "NY", "country": None}


def test_resolve_golden_record_null_fill_picks_majority_after_minority() -> None:
    # Arrange: minority "CA" appears before majority "NY" in records; medoid has region=None.
    columns = ("postcode", "city", "region")
    records: list[dict[str, str | None]] = [
        {"postcode": "10001", "city": "New York", "region": None},
        {"postcode": "10001", "city": "New York", "region": None},
        {"postcode": "10001", "city": "New York", "region": None},
        {"postcode": "90210", "city": "LA", "region": "CA"},
        {"postcode": "80001", "city": "Albany", "region": "NY"},
        {"postcode": "70001", "city": "Buffalo", "region": "NY"},
    ]

    # Act
    golden = resolve_golden_record_fd_mpd(records, columns, valid_fd_tuples=None)

    # Assert
    assert golden == {"postcode": "10001", "city": "New York", "region": "NY"}


def test_resolve_golden_record_breaks_medoid_agree_tie_by_non_null_count() -> None:
    # Arrange: rec 0 (agree=1, non_null=1) ties rec 1 (agree=1, non_null=2) on agree;
    # if non_null tie-break were ignored, rec 0 would win and null-fill b="w" instead of keeping b="y".
    columns = ("a", "b")
    records: list[dict[str, str | None]] = [
        {"a": "x", "b": None},
        {"a": "x", "b": "y"},
        {"a": "z", "b": "w"},
        {"a": "q", "b": "w"},
    ]

    # Act
    golden = resolve_golden_record_fd_mpd(records, columns, valid_fd_tuples=None)

    # Assert
    assert golden == {"a": "x", "b": "y"}


def test_resolve_golden_record_medoid_anchor_bonus_overrides_raw_column_counts() -> None:
    # Arrange: medoid is ("m1", "m2", None) (agree=4); raw counts favor ("f1", "f2", "z") (log(25) > log(16)),
    # but +2*log(2) medoid anchor bonus lifts ("m1", "m2", "z") to log(64) > log(25).
    columns = ("a", "b", "c")
    records: list[Mapping[str, str | None]] = [
        {"a": "m1", "b": "m2", "c": None},
        {"a": "m1", "b": "m2", "c": None},
        {"a": "m1", "b": "m2", "c": None},
        *[{"a": "f1", "b": f"ub{i}", "c": f"uc{i}"} for i in range(4)],
        *[{"a": f"ua{i}", "b": "f2", "c": f"vc{i}"} for i in range(4)],
    ]
    valid_fd_tuples = [("f1", "f2", "z"), ("m1", "m2", "z")]

    # Act
    golden = resolve_golden_record_fd_mpd(records, columns, valid_fd_tuples=valid_fd_tuples)

    # Assert
    assert golden == {"a": "m1", "b": "m2", "c": "z"}


def test_resolve_golden_record_clean_fd_valid_medoid_fast_path_beats_scattered_product() -> None:
    # Arrange: medoid ("m1", "m2", "m3") has agree=12 (5 copies) and is clean + FD-valid.
    # Scattered "f1"/"f2"/"f3" (12 each, agree=11) have higher _pick_best_fd_tuple score (13^3=2197 > 6^3*2^3=1728),
    # so bypassing the clean-medoid fast path would return ("f1", "f2", "f3").
    columns = ("a", "b", "c")
    records: list[dict[str, str]] = [
        *[{"a": "m1", "b": "m2", "c": "m3"} for _ in range(5)],
        *[{"a": "f1", "b": f"b1_{i}", "c": f"c1_{i}"} for i in range(12)],
        *[{"a": f"a2_{i}", "b": "f2", "c": f"c2_{i}"} for i in range(12)],
        *[{"a": f"a3_{i}", "b": f"b3_{i}", "c": "f3"} for i in range(12)],
    ]
    valid_fd_tuples = [("f1", "f2", "f3"), ("m1", "m2", "m3")]

    # Act
    golden = resolve_golden_record_fd_mpd(records, columns, valid_fd_tuples=valid_fd_tuples)

    # Assert
    assert golden == {"a": "m1", "b": "m2", "c": "m3"}


def test_resolve_golden_record_candidate_fd_tuple_with_none_does_not_gain_null_agreement() -> None:
    # Arrange: medoid is ("x", None). If None==None counted as a medoid agreement, ("x", None) would tie ("x", "y")
    # at log(12) and win by list order; ignoring null agreements leaves ("x", None) at log(6) < log(12).
    columns = ("a", "b")
    records: list[dict[str, str | None]] = [{"a": "x", "b": None}, {"a": "x", "b": None}, {"a": "q", "b": "y"}]
    valid_fd_tuples = [("x", None), ("x", "y")]

    # Act
    golden = resolve_golden_record_fd_mpd(records, columns, valid_fd_tuples=valid_fd_tuples)

    # Assert
    assert golden == {"a": "x", "b": "y"}


def test_resolve_golden_record_validation_and_empty_columns() -> None:
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match="records must not be empty"):
        resolve_golden_record_fd_mpd([], ("postcode",))

    assert resolve_golden_record_fd_mpd([{"postcode": "10001"}], ()) == {}

    with pytest.raises(ValueError, match="valid_fd_tuples must not be empty"):
        resolve_golden_record_fd_mpd([{"postcode": None}], ("postcode",), valid_fd_tuples=[])

    with pytest.raises(ValueError, match="FD tuple length"):
        resolve_golden_record_fd_mpd(
            [{"postcode": "10001", "city": None}], ("postcode", "city"), valid_fd_tuples=[("10001",)]
        )


def test_resolve_golden_record_nested_list_struct_and_canonical_tie_break() -> None:
    """Verify W3-S2-09 LIST/STRUCT/set/bytearray hashability and W3-S3-05 order-independent canonical tie-breaking."""
    cols = ("tags", "meta", "raw_set", "buf")
    r_a: dict[str, Any] = {
        "tags": ["b", "c"],
        "meta": {"z": 2, "a": [1]},
        "raw_set": {"y", "x"},
        "buf": bytearray(b"zz"),
    }
    r_b: dict[str, Any] = {
        "tags": ["a", "b"],
        "meta": {"a": [1], "z": 1},
        "raw_set": {"x", "y"},
        "buf": bytearray(b"aa"),
    }
    r_null: dict[str, Any] = {"tags": ["a", "b"], "meta": None, "raw_set": {"x", "y"}, "buf": None}

    # Exact symmetric tie between r_a and r_b -> canonical serialized representation picks r_b regardless of input order.
    assert resolve_golden_record_fd_mpd([r_a, r_b], cols) == r_b
    assert resolve_golden_record_fd_mpd([r_b, r_a], cols) == r_b

    # Null-fill and FD-tuple repair with nested LIST/STRUCT values and tied FD candidates.
    g_fill = resolve_golden_record_fd_mpd([r_null, r_null, r_a, r_b], ("tags", "meta"))
    assert g_fill == {"tags": ["a", "b"], "meta": {"a": [1], "z": 1}}

    fds = [(["a", "b"], {"k": "zeta"}), (["a", "b"], {"k": "alpha"})]
    assert resolve_golden_record_fd_mpd(
        [{"tags": ["a", "b"], "meta": None}], ("tags", "meta"), valid_fd_tuples=fds
    ) == {"tags": ["a", "b"], "meta": {"k": "alpha"}}
    assert resolve_golden_record_fd_mpd(
        [{"tags": ["a", "b"], "meta": None}], ("tags", "meta"), valid_fd_tuples=list(reversed(fds))
    ) == {"tags": ["a", "b"], "meta": {"k": "alpha"}}


def test_pool_rubin_rules_exact_arithmetic() -> None:
    # Arrange
    estimates = [1.0, 2.0, 3.0, 4.0, 5.0]
    within_variances = [0.5, 0.5, 0.5, 0.5, 0.5]

    # Act
    pooled = pool_rubin_rules(estimates, within_variances)

    # Assert
    assert pooled["q_bar"] == pytest.approx(3.0)
    assert pooled["u_bar"] == pytest.approx(0.5)
    assert pooled["b_var"] == pytest.approx(2.5)
    assert pooled["t_var"] == pytest.approx(3.5)
    assert pooled["se"] == pytest.approx(math.sqrt(3.5))
    assert pooled["df"] == pytest.approx(49.0 / 9.0)


def test_pool_rubin_rules_zero_between_and_zero_within_boundaries() -> None:
    # Arrange / Act
    zero_between = pool_rubin_rules([2.5, 2.5, 2.5], [0.16, 0.16, 0.16])
    near_zero_between = pool_rubin_rules([0.0, 1e-160], [1e4, 1e4])
    zero_within = pool_rubin_rules([1.0, 3.0, 5.0], [0.0, 0.0, 0.0])

    # Assert
    assert zero_between["b_var"] == pytest.approx(0.0)
    assert zero_between["t_var"] == pytest.approx(0.16)
    assert zero_between["se"] == pytest.approx(0.4)
    assert zero_between["df"] is None
    assert near_zero_between["df"] is None
    assert json.dumps(zero_between, allow_nan=False)
    assert json.dumps(near_zero_between, allow_nan=False)

    assert zero_within["u_bar"] == pytest.approx(0.0)
    assert zero_within["b_var"] == pytest.approx(4.0)
    assert zero_within["t_var"] == pytest.approx(4.0 * (1.0 + 1.0 / 3.0))
    assert zero_within["df"] == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("estimates", "within_variances", "match"),
    [
        ([], [], "At least 2 imputations"),
        ([1.0], [0.1], "At least 2 imputations"),
        ([1.0, 2.0], [0.1], "equal length"),
        ([1.0, 2.0], [0.1, -0.01], "non-negative"),
        ([1.0, math.nan], [0.1, 0.1], "finite"),
        ([1.0, 2.0], [0.1, math.inf], "finite"),
    ],
)
def test_pool_rubin_rules_validation_guards(estimates: list[float], within_variances: list[float], match: str) -> None:
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match=match):
        pool_rubin_rules(estimates, within_variances)


def test_imputation_mi_edge_zero_and_singleton_nodes(temp_project_store: Any) -> None:
    """Verify _mi_imputation_estimands_sql(total_nodes=0) and 1-node / 2-node CI clamping in posterior MI."""
    import threading

    import duckdb

    from fused_engine.export import imputation as imp_mod
    from fused_engine.export import run_export_job
    from fused_engine.jobs.context import JobContext

    con_mem = duckdb.connect(":memory:")
    try:
        con_mem.execute("CREATE TEMP TABLE empty_comp (node VARCHAR, root VARCHAR)")
        assert imp_mod._mi_imputation_estimands_sql(con_mem, "empty_comp", 0) == (0.0, 0.0, 0.0, 0.0, 0)
    finally:
        con_mem.close()

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, name VARCHAR)")
    con.execute("INSERT INTO clusters VALUES ('c1', 'u1', 'Solo')")
    out = run_export_job(
        JobContext(
            "j_mi_1node",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "mi_1n.parquet",
                "mi_imputations": 2,
            },
            temp_project_store,
            threading.Event(),
        )
    )
    pooled = json.loads(out.with_name(f"{out.name}.rubin_pooled.json").read_text(encoding="utf-8"))
    assert pooled["duplicate_rate"]["q_bar"] == 0.0
    assert pooled["duplicate_rate"]["df"] is None
    assert pooled["mean_cluster_size"]["q_bar"] == 1.0
    assert pooled["mean_cluster_size"]["df"] is None


_CELL_STRAT: st.SearchStrategy[Any] = st.one_of(
    st.none(),
    st.sampled_from(["a", "b", "c"]),
    st.lists(st.sampled_from(["x", "y"]), max_size=2),
    st.dictionaries(st.sampled_from(["k1", "k2"]), st.integers(0, 3), max_size=2),
)


@given(
    records=st.lists(st.fixed_dictionaries({"c1": _CELL_STRAT, "c2": _CELL_STRAT}), min_size=1, max_size=6),
    fd_tuples=st.one_of(st.none(), st.lists(st.tuples(_CELL_STRAT, _CELL_STRAT), min_size=1, max_size=5)),
    perm_seed=st.integers(0, 1000),
)
@settings(max_examples=capped_examples(40), deadline=None)
def test_prop_resolve_golden_record_permutation_invariance_and_fd_validity(
    records: list[dict[str, Any]], fd_tuples: list[tuple[Any, Any]] | None, perm_seed: int
) -> None:
    """Property (W3-S3-06): survivorship is permutation-invariant across records & valid_fd_tuples, supports LIST/STRUCT, and emits FD-valid tuples."""
    import random

    cols = ("c1", "c2")
    rng = random.Random(perm_seed)
    shuffled_recs = list(records)
    rng.shuffle(shuffled_recs)
    shuffled_fds = None if fd_tuples is None else list(fd_tuples)
    if shuffled_fds is not None:
        rng.shuffle(shuffled_fds)

    g1 = resolve_golden_record_fd_mpd(records, cols, valid_fd_tuples=fd_tuples)
    g2 = resolve_golden_record_fd_mpd(shuffled_recs, cols, valid_fd_tuples=shuffled_fds)
    assert g1 == g2
    assert set(g1.keys()) == {"c1", "c2"}
    if fd_tuples is not None:
        assert (g1["c1"], g1["c2"]) in fd_tuples


@given(
    pairs=st.lists(
        st.tuples(
            st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0.0, max_value=1e4, allow_nan=False, allow_infinity=False),
        ),
        min_size=2,
        max_size=10,
    )
)
@settings(max_examples=capped_examples(40), deadline=None)
def test_prop_pool_rubin_rules_variance_bounds_and_strict_json(pairs: list[tuple[float, float]]) -> None:
    """Property (W3-S3-06): Rubin's Rules satisfies T >= U_bar >= 0, df >= M - 1 when finite, df is None when B == 0 or overflow, and strict JSON safety."""
    estimates = [p[0] for p in pairs]
    within = [p[1] for p in pairs]
    res = pool_rubin_rules(estimates, within)
    assert json.dumps(res, allow_nan=False)
    u_bar = res["u_bar"]
    b_var = res["b_var"]
    t_var = res["t_var"]
    se = res["se"]
    df = res["df"]
    assert u_bar is not None
    assert b_var is not None
    assert t_var is not None
    assert se is not None
    assert u_bar >= 0.0
    assert b_var >= 0.0
    assert t_var + 1e-12 >= u_bar
    assert se == pytest.approx(math.sqrt(t_var))
    if b_var == 0.0:
        assert df is None
    elif df is not None:
        assert math.isfinite(df)
        assert df + 1e-7 >= len(pairs) - 1


def test_parse_survivorship_config_and_all_column_strategies() -> None:
    from fused_engine.export import parse_survivorship_config, resolve_cluster_golden_record
    from fused_engine.schemas import SurvivorshipConfig

    default_cfg = parse_survivorship_config(None)
    assert default_cfg.default_strategy == "medoid"
    assert parse_survivorship_config({"survivorship": default_cfg}) is default_cfg
    parsed = parse_survivorship_config(
        {"survivorship": {"enabled": True, "default_strategy": "most_frequent", "source_priority": ["a", "b"]}}
    )
    assert parsed.enabled is True
    assert parsed.source_priority == ["a", "b"]

    assert resolve_cluster_golden_record([{"a": 1}], (), default_cfg) == ({}, [])

    recs = [
        {"source_dataset": "b", "name": "Al", "city": "NYC", "tag": "v1", "empty": None},
        {"source_dataset": "a", "name": "Alice Smith", "city": "Boston", "tag": "v2", "empty": None},
        {"source_dataset": "c", "name": "Alice", "city": "Boston", "tag": "v3", "empty": None},
    ]
    surv = SurvivorshipConfig(
        enabled=True,
        default_strategy="medoid",
        source_priority=["a", "b", "c"],
        column_strategies={
            "name": "most_complete",
            "city": "most_frequent",
            "tag": "most_recent",
            "empty": "most_complete",
        },
        fd_groups=[["single_col"]],
    )
    golden, conflicts = resolve_cluster_golden_record(recs, ("name", "city", "tag", "empty"), surv)
    assert golden == {"name": "Alice Smith", "city": "Boston", "tag": "v3", "empty": None}
    assert {c["column"] for c in conflicts} == {"name", "city", "tag"}

    sp_cfg = SurvivorshipConfig(enabled=True, default_strategy="source_priority", source_priority=["a", "b"])
    g_sp, _ = resolve_cluster_golden_record(recs, ("name",), sp_cfg)
    assert g_sp["name"] == "Alice Smith"

    # Same-source tie breaks deterministically via canonical key regardless of order
    tied = [{"source_dataset": "a", "name": "Zed"}, {"source_dataset": "a", "name": "Amy"}]
    assert resolve_cluster_golden_record(tied, ("name",), sp_cfg)[0]["name"] == "Amy"
    assert resolve_cluster_golden_record(list(reversed(tied)), ("name",), sp_cfg)[0]["name"] == "Amy"


def test_preview_and_export_edge_cases_for_golden_and_mi(temp_project_store: Any) -> None:
    import threading

    from fused_engine.export import preview_golden_records, run_export_job
    from fused_engine.jobs.context import JobContext
    from fused_engine.schemas import SurvivorshipConfig

    con = temp_project_store.get_duckdb_connection()
    # Missing clusters table -> empty preview and explicit ValueError on export
    empty_prev = preview_golden_records(con, temp_project_store, SurvivorshipConfig())
    assert empty_prev["preview"] == []

    with pytest.raises(ValueError, match="No clusters table available for golden-record export"):
        run_export_job(
            JobContext(
                "j_g_miss",
                "export",
                {"export_type": "golden_records", "format": "parquet", "destination_path": "g.parquet"},
                temp_project_store,
                threading.Event(),
            )
        )

    with pytest.raises(ValueError, match="mi_imputations must be at least 2"):
        run_export_job(
            JobContext(
                "j_mi_1",
                "export",
                {
                    "export_type": "posterior_mi",
                    "format": "parquet",
                    "destination_path": "m.parquet",
                    "mi_imputations": 1,
                },
                temp_project_store,
                threading.Event(),
            )
        )

    with pytest.raises(ValueError, match="mi_imputations must be at least 2"):
        run_export_job(
            JobContext(
                "j_mi_0",
                "export",
                {
                    "export_type": "posterior_mi",
                    "format": "parquet",
                    "destination_path": "m0.parquet",
                    "mi_imputations": 0,
                },
                temp_project_store,
                threading.Event(),
            )
        )

    with pytest.raises(ValueError, match="No clusters table available for posterior MI export"):
        run_export_job(
            JobContext(
                "j_mi_miss",
                "export",
                {
                    "export_type": "posterior_mi",
                    "format": "parquet",
                    "destination_path": "m.parquet",
                    "mi_imputations": 5,
                },
                temp_project_store,
                threading.Event(),
            )
        )

    # Empty clusters table -> golden export succeeds cleanly with 0 rows
    con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, name VARCHAR)")
    out_empty = run_export_job(
        JobContext(
            "j_g_empty",
            "export",
            {
                "export_type": "golden_records",
                "format": "csv",
                "destination_path": "g_empty.csv",
                "include_conflict_audit": False,
            },
            temp_project_store,
            threading.Event(),
        )
    )
    assert out_empty.is_file()

    # Single-record cluster + match_weight-only scored_pairs (no match_probability) + columns subset
    con.execute("INSERT INTO clusters VALUES ('c1', 'u1', 'Alice'), ('c1', 'u2', 'Alicia')")
    con.execute("CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")
    con.execute("INSERT INTO scored_pairs VALUES ('u1', 'u2', 1.5), ('u1', 'u2', NULL)")

    # Disabled survivorship config must fall back to default medoid resolution (ignoring custom overrides)
    cfg = temp_project_store.read_config()
    cfg["survivorship"] = {
        "enabled": False,
        "default_strategy": "most_complete",
        "column_strategies": {"name": "most_complete"},
        "source_priority": [],
        "fd_groups": [],
        "conflict_audit": False,
    }
    temp_project_store.write_config(cfg)
    out_sub = run_export_job(
        JobContext(
            "j_g_sub",
            "export",
            {
                "export_type": "golden_records",
                "format": "csv",
                "destination_path": "g_sub.csv",
                "columns": ["name"],
                "include_conflict_audit": False,
            },
            temp_project_store,
            threading.Event(),
        )
    )
    assert out_sub.is_file()
    assert "Alice" in out_sub.read_text(encoding="utf-8")

    out_mi = run_export_job(
        JobContext(
            "j_mi_w",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "mi_w.parquet",
                "mi_imputations": 4,
            },
            temp_project_store,
            threading.Event(),
        )
    )
    assert out_mi.is_file()
    assert out_mi.with_name(f"{out_mi.name}.rubin_pooled.json").is_file()

    # Scored pairs without probability or weight columns -> gracefully returns 0 edges
    con.execute("DROP TABLE scored_pairs; CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR)")
    out_mi_no_score = run_export_job(
        JobContext(
            "j_mi_ns",
            "export",
            {"export_type": "posterior_mi", "format": "csv", "destination_path": "mi_ns.csv", "mi_imputations": 3},
            temp_project_store,
            threading.Event(),
        )
    )
    assert out_mi_no_score.is_file()


@pytest.mark.asyncio
async def test_outputs_survivorship_get_and_put_unit(client: Any, temp_project_store: Any) -> None:
    r0 = await client.get("/api/v1/outputs/survivorship")
    assert r0.status_code == 200
    assert r0.json()["config"]["enabled"] is False
    assert r0.json()["preview"] == []

    payload = {
        "enabled": True,
        "default_strategy": "fd_mpd",
        "source_priority": ["s1", "s2"],
        "column_strategies": {"email": "most_recent"},
        "fd_groups": [["zip", "city"]],
        "conflict_audit": True,
    }
    r1 = await client.put("/api/v1/outputs/survivorship", json=payload)
    assert r1.status_code == 200
    assert r1.json()["config"] == payload
    assert temp_project_store.read_config()["survivorship"] == payload


def test_golden_records_chunked_streaming_and_bounded_memory(temp_project_store: Any) -> None:
    """Verify F-075: Golden Records streams chunks across >1000 clusters with singleton SQL fast path and bounded Python heap."""
    import threading
    import tracemalloc

    from fused_engine.export import run_export_job
    from fused_engine.jobs.context import JobContext
    from fused_engine.schemas import SurvivorshipConfig

    con = temp_project_store.get_duckdb_connection()
    # 1,250 multi-record clusters (2 rows each, with name conflict on even clusters) + 500 singletons = 1,750 clusters
    con.execute(
        """
        CREATE TABLE clusters AS
        SELECT 'mc_' || printf('%04d', i) AS cluster_id, 'u_' || (2 * i)::VARCHAR AS unique_id, 'a' AS source_dataset, 'Alice_' || i::VARCHAR AS name FROM range(1250) t(i)
        UNION ALL
        SELECT 'mc_' || printf('%04d', i) AS cluster_id, 'u_' || (2 * i + 1)::VARCHAR AS unique_id, 'b' AS source_dataset,
               CASE WHEN i % 2 = 0 THEN 'Alicia_' || i::VARCHAR ELSE 'Alice_' || i::VARCHAR END AS name FROM range(1250) t(i)
        UNION ALL
        SELECT 'sg_' || printf('%04d', i) AS cluster_id, 's_' || i::VARCHAR AS unique_id, 'a' AS source_dataset, 'Solo_' || i::VARCHAR AS name FROM range(500) t(i)
        """
    )
    cfg = temp_project_store.read_config()
    cfg["survivorship"] = SurvivorshipConfig(
        enabled=True, default_strategy="source_priority", source_priority=["a", "b"], conflict_audit=True
    ).model_dump(mode="json")
    temp_project_store.write_config(cfg)

    tracemalloc.start()
    try:
        out = run_export_job(
            JobContext(
                "j_f075",
                "export",
                {"export_type": "golden_records", "format": "parquet", "destination_path": "f075.parquet"},
                temp_project_store,
                threading.Event(),
            )
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    cnt, sg_cnt, conf_cnt = con.execute(
        f"SELECT COUNT(*), SUM(CASE WHEN cluster_size = 1 THEN 1 ELSE 0 END), SUM(CASE WHEN conflict_count > 0 THEN 1 ELSE 0 END) FROM read_parquet('{out.as_posix()}')"
    ).fetchone() or (0, 0, 0)
    assert (cnt, sg_cnt, conf_cnt) == (1750, 500, 625)
    lineage = json.loads(out.with_name(f"{out.name}.lineage.json").read_text(encoding="utf-8"))
    assert lineage["golden_clusters_count"] == 1750
    assert lineage["conflicted_clusters_count"] == 625
    assert peak_bytes < 10 * 1024 * 1024


def test_posterior_mi_duckdb_components_and_bounded_memory(temp_project_store: Any) -> None:
    """Verify F-076: Posterior MI computes multi-hop connected components & Rubin estimands in DuckDB with O(1) Python heap."""
    import threading
    import tracemalloc

    from fused_engine.export import run_export_job
    from fused_engine.jobs.context import JobContext

    con = temp_project_store.get_duckdb_connection()
    # Deterministic chain u1-u2-u3-u4 (p=1.0), pair u5-u6 (p=1.0), singleton u7, plus out-of-clusters edge u1-u999
    con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, name VARCHAR)")
    con.executemany("INSERT INTO clusters VALUES (?, ?, ?)", [(f"c{i}", f"u{i}", f"N{i}") for i in range(1, 8)])
    con.execute("CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE)")
    con.executemany(
        "INSERT INTO scored_pairs VALUES (?, ?, ?)",
        [
            ("u1", "u2", 1.0),
            ("u2", "u3", 1.0),
            ("u3", "u4", 1.0),
            ("u5", "u6", 1.0),
            ("u1", "u999", 1.0),
            ("u4", "u7", 0.0),
        ],
    )

    out = run_export_job(
        JobContext(
            "j_f076_det",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "f076_det.parquet",
                "mi_imputations": 4,
            },
            temp_project_store,
            threading.Event(),
        )
    )
    imp1 = dict(
        con.execute(
            f"SELECT unique_id, cluster_id FROM read_parquet('{out.as_posix()}') WHERE imputation_id = 1"
        ).fetchall()
    )
    assert imp1 == {
        "u1": "mi_01_u1",
        "u2": "mi_01_u1",
        "u3": "mi_01_u1",
        "u4": "mi_01_u1",
        "u5": "mi_01_u5",
        "u6": "mi_01_u5",
        "u7": "mi_01_u7",
    }
    pooled = json.loads(out.with_name(f"{out.name}.rubin_pooled.json").read_text(encoding="utf-8"))
    assert pooled["duplicate_rate"]["q_bar"] == pytest.approx(4.0 / 7.0)
    assert pooled["mean_cluster_size"]["q_bar"] == pytest.approx(7.0 / 3.0)
    assert pooled["mean_cluster_size"]["df"] == pytest.approx((3.0 / 5.0) * 2.0, rel=1e-12)

    # Bounded Python memory check on N=4,000 rows, M=10 imputations (40,000 output rows, 2,000 edges)
    con.execute(
        "CREATE OR REPLACE TABLE clusters AS SELECT 'c_' || (i // 2)::VARCHAR AS cluster_id, 'u_' || i::VARCHAR AS unique_id, 'Name_' || i::VARCHAR AS name FROM range(4000) t(i)"
    )
    con.execute(
        "CREATE OR REPLACE TABLE scored_pairs AS SELECT 'u_' || (2 * i)::VARCHAR AS unique_id_l, 'u_' || (2 * i + 1)::VARCHAR AS unique_id_r, 0.75::DOUBLE AS match_probability FROM range(2000) t(i)"
    )
    tracemalloc.start()
    try:
        out_big = run_export_job(
            JobContext(
                "j_f076_big",
                "export",
                {
                    "export_type": "posterior_mi",
                    "format": "parquet",
                    "destination_path": "f076_big.parquet",
                    "mi_imputations": 10,
                },
                temp_project_store,
                threading.Event(),
            )
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_big.as_posix()}')").fetchone() == (40_000,)
    assert peak_bytes < 2 * 1024 * 1024


def test_fd_mpd_duckdb_bounded_lookup_and_preview_no_full_fetchall(temp_project_store: Any) -> None:
    """Verify F-109: FD-MPD preview & export materialize FDs in DuckDB and never .fetchall() all FD tuples into Python."""
    from fused_engine.export import preview_golden_records
    from fused_engine.schemas import SurvivorshipConfig

    con = temp_project_store.get_duckdb_connection()
    # 3,000 distinct postcodes (2,500 sharing region='CA') + 3 preview clusters (franken repair, clean medoid, all-NULL global_min)
    con.execute(
        """
        CREATE TABLE clusters AS
        SELECT 'c_00_franken' AS cluster_id, 'u1' AS unique_id, '10001' AS postcode, 'New York' AS city, 'CA' AS region
        UNION ALL SELECT 'c_00_franken', 'u2', '10001', 'Brooklyn', 'NY'
        UNION ALL SELECT 'c_00_franken', 'u3', '90210', 'New York', 'CA'
        UNION ALL SELECT 'c_01_allnull', 'u4', NULL, NULL, NULL
        UNION ALL SELECT 'c_01_allnull', 'u5', NULL, NULL, NULL
        UNION ALL SELECT 'c_02_ref_ny', 'u6', '10001', 'New York', 'NY'
        UNION ALL SELECT 'c_02_ref_ny', 'u7', '10001', 'New York', 'NY'
        UNION ALL SELECT 'c_03_ref_bh', 'u8', '90210', 'Beverly Hills', 'CA'
        UNION ALL SELECT 'c_03_ref_bh', 'u9', '90210', 'Beverly Hills', 'CA'
        UNION ALL SELECT 's_' || printf('%04d', i), 'su_' || i::VARCHAR, printf('%05d', 20000 + i), 'City_' || i::VARCHAR, CASE WHEN i < 2500 THEN 'CA' ELSE 'TX' END
        FROM range(3000) t(i)
        """
    )
    max_fetched = 0

    class _FetchSpyResult:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def fetchall(self) -> list[Any]:
            nonlocal max_fetched
            rows = list(self._inner.fetchall())
            max_fetched = max(max_fetched, len(rows))
            return rows

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    class _FetchSpyCon:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
            return _FetchSpyResult(self._inner.execute(sql, *args, **kwargs))

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    surv = SurvivorshipConfig(enabled=True, default_strategy="fd_mpd", fd_groups=[["postcode", "city", "region"]])
    res = preview_golden_records(_FetchSpyCon(con), temp_project_store, surv, limit=2)
    by_cid = {item["cluster_id"]: item["golden_record"] for item in res["preview"]}
    assert by_cid["c_00_franken"] == {"postcode": "10001", "city": "New York", "region": "NY"}
    assert by_cid["c_01_allnull"] == {"postcode": "10001", "city": "New York", "region": "NY"}
    # Crucially, none of the 3,000 FD tuples were bulk-fetched into Python
    assert max_fetched <= 32


def test_enriched_clusters_view_has_no_select_star(temp_project_store: Any) -> None:
    """Verify F-078(export.py): enriched survivorship view emits explicit column projections without SELECT *."""
    import sqlglot
    from sqlglot import exp as sg_exp

    from fused_engine.export import preview_golden_records
    from fused_engine.schemas import SurvivorshipConfig

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_a (unique_id VARCHAR, name VARCHAR, city VARCHAR); INSERT INTO src_a VALUES ('1', 'Alice', 'Manila')"
    )
    con.execute(
        "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', '1')"
    )
    cfg = temp_project_store.read_config()
    cfg["sources"] = [{"name": "a"}]
    temp_project_store.write_config(cfg)

    view_sqls: list[str] = []

    class _ViewSpyCon:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
            if "CREATE OR REPLACE TEMP VIEW" in sql and "_fuse_enr_cl_" in sql:
                view_sqls.append(sql)
            return self._inner.execute(sql, *args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    res = preview_golden_records(_ViewSpyCon(con), temp_project_store, SurvivorshipConfig(enabled=True))
    assert res["preview"][0]["golden_record"] == {"name": "Alice", "city": "Manila"}
    assert len(view_sqls) == 1
    parsed = sqlglot.parse_one(view_sqls[0], read="duckdb")
    assert list(parsed.find_all(sg_exp.Star)) == []

    # Empty-cfg fallback with 2 source tables and prefixed UIDs detects composite keys cleanly
    con.execute(
        "CREATE TABLE src_b (unique_id VARCHAR, name VARCHAR, city VARCHAR); INSERT INTO src_b VALUES ('2', 'Bob', 'Cebu')"
    )
    con.execute(
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'a:1'), ('c1', 'b:2')"
    )
    temp_project_store.write_config({})
    res_pref = preview_golden_records(con, temp_project_store, SurvivorshipConfig(enabled=True))
    assert res_pref["preview"][0]["cluster_size"] == 2
    assert res_pref["preview"][0]["golden_record"]["name"] in {"Alice", "Bob"}


def test_posterior_mi_seed_reproducibility_invariant_to_scored_pairs_row_order(temp_project_store: Any) -> None:
    """Verify F-076: Posterior MI draws are invariant to scored_pairs insertion/scan order for the same seed."""
    import threading

    from fused_engine.export import run_export_job
    from fused_engine.jobs.context import JobContext

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, name VARCHAR)")
    con.executemany("INSERT INTO clusters VALUES (?, ?, ?)", [(f"c{i}", f"u{i}", f"N{i}") for i in range(1, 9)])
    edge_rows = [
        ("u1", "u2", 0.5),
        ("u1", "u2", 0.35),
        ("u2", "u3", 0.6),
        ("u3", "u4", 0.45),
        ("u5", "u6", 0.55),
        ("u6", "u7", 0.4),
        ("u7", "u8", 0.5),
    ]

    con.execute(
        "CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE)"
    )
    con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?)", edge_rows)
    out_fwd = run_export_job(
        JobContext(
            "j_mi_fwd",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "mi_fwd.parquet",
                "mi_imputations": 8,
            },
            temp_project_store,
            threading.Event(),
        )
    )

    con.execute(
        "CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE)"
    )
    con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?)", list(reversed(edge_rows)))
    out_rev = run_export_job(
        JobContext(
            "j_mi_rev",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "mi_rev.parquet",
                "mi_imputations": 8,
            },
            temp_project_store,
            threading.Event(),
        )
    )

    rows_fwd = con.execute(
        f"SELECT imputation_id, cluster_id, unique_id FROM read_parquet('{out_fwd.as_posix()}') ORDER BY 1, 3"
    ).fetchall()
    rows_rev = con.execute(
        f"SELECT imputation_id, cluster_id, unique_id FROM read_parquet('{out_rev.as_posix()}') ORDER BY 1, 3"
    ).fetchall()
    assert rows_fwd == rows_rev


def test_fd_mpd_five_column_group_matches_exact_optimum(temp_project_store: Any) -> None:
    """Verify F-109: >=5-column FD groups find exact multi-column dependent intersections via match-signature partitioning."""
    from fused_engine.export import preview_golden_records
    from fused_engine.schemas import SurvivorshipConfig

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        """
        CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, a VARCHAR, b VARCHAR, c VARCHAR, d VARCHAR, e VARCHAR);
        INSERT INTO clusters VALUES
            ('c0', 'u1', NULL, 'B1', 'C1', NULL, NULL),
            ('c0', 'u2', NULL, 'B1', 'C1', NULL, NULL),
            ('c1', 'u3', 'a1', 'B1', 'C0', 'D0', 'E0'),
            ('c2', 'u4', 'a2', 'B0', 'C1', 'D0', 'E0'),
            ('c3', 'u5', 'a3', 'B1', 'C1', 'D0', 'E0'),
            ('c4', 'u6', 'a4', 'B1', 'C1', 'D9', 'E9');
        """
    )
    surv = SurvivorshipConfig(enabled=True, default_strategy="fd_mpd", fd_groups=[["a", "b", "c", "d", "e"]])
    res = preview_golden_records(con, temp_project_store, surv, limit=5)
    c0_golden = next(item["golden_record"] for item in res["preview"] if item["cluster_id"] == "c0")
    exact = resolve_golden_record_fd_mpd(
        [
            {"a": None, "b": "B1", "c": "C1", "d": None, "e": None},
            {"a": None, "b": "B1", "c": "C1", "d": None, "e": None},
        ],
        ("a", "b", "c", "d", "e"),
        valid_fd_tuples=[
            ("a1", "B1", "C0", "D0", "E0"),
            ("a2", "B0", "C1", "D0", "E0"),
            ("a3", "B1", "C1", "D0", "E0"),
            ("a4", "B1", "C1", "D9", "E9"),
        ],
    )
    assert c0_golden == exact == {"a": "a3", "b": "B1", "c": "C1", "d": "D0", "e": "E0"}


def test_survivorship_default_strategy_preserves_fd_repaired_columns_unless_overridden() -> None:
    """Verify default_strategy (source_priority/most_frequent) does not overwrite FD-repaired columns unless overridden."""
    from fused_engine.export import resolve_cluster_golden_record
    from fused_engine.schemas import SurvivorshipConfig

    recs = [
        {"source_dataset": "a", "postcode": "10001", "city": "New York", "region": "CA", "email": "a@example.com"},
        {"source_dataset": "b", "postcode": "10001", "city": "Brooklyn", "region": "NY", "email": "b@example.com"},
        {"source_dataset": "b", "postcode": "90210", "city": "New York", "region": "CA", "email": "b@example.com"},
    ]
    valid_fds: dict[tuple[str, ...], list[tuple[Any, ...]]] = {
        ("postcode", "city", "region"): [("10001", "New York", "NY"), ("90210", "Beverly Hills", "CA")]
    }

    cfg = SurvivorshipConfig(
        enabled=True,
        default_strategy="source_priority",
        source_priority=["a", "b"],
        fd_groups=[["postcode", "city", "region"]],
    )
    golden, conflicts = resolve_cluster_golden_record(
        recs, ("postcode", "city", "region", "email"), cfg, valid_fd_by_group=valid_fds
    )
    assert (golden["postcode"], golden["city"], golden["region"]) == ("10001", "New York", "NY")
    assert golden["email"] == "a@example.com"
    by_col = {c["column"]: c for c in conflicts}
    assert by_col["region"]["strategy"] == "fd_mpd"
    assert by_col["email"]["strategy"] == "source_priority"

    # Explicit column_strategies override still takes precedence over fd_groups
    cfg_ov = cfg.model_copy(update={"column_strategies": {"region": "source_priority"}})
    golden_ov, _ = resolve_cluster_golden_record(
        recs, ("postcode", "city", "region", "email"), cfg_ov, valid_fd_by_group=valid_fds
    )
    assert golden_ov["region"] == "CA"

    # Missing-column FD group is skipped via continue so subsequent valid FD groups still repair
    multi_fds: dict[tuple[str, ...], list[tuple[Any, ...]]] = {
        ("missing_col", "postcode"): [("x", "90210")],
        **valid_fds,
    }
    golden_multi, _ = resolve_cluster_golden_record(
        recs, ("postcode", "city", "region", "email"), cfg, valid_fd_by_group=multi_fds
    )
    assert (golden_multi["postcode"], golden_multi["city"], golden_multi["region"]) == ("10001", "New York", "NY")


@given(
    pairs=st.lists(
        st.tuples(
            st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0.0, max_value=1e3, allow_nan=False, allow_infinity=False),
        ),
        min_size=2,
        max_size=10,
    ),
    df_com=st.floats(min_value=1.0, max_value=1e5, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=capped_examples(50), deadline=None)
def test_prop_pool_rubin_barnard_df_and_ci_invariants(pairs: list[tuple[float, float]], df_com: float) -> None:
    """Property: Barnard-Rubin df_br satisfies 0 < df_br <= min(df_old, df_com), finite at b_var==0, valid CI/fmi/r_m/JSON."""
    estimates = [p[0] for p in pairs]
    within = [p[1] for p in pairs]
    old = pool_rubin_rules(estimates, within)
    res = pool_rubin_rules(estimates, within, df_com=df_com)
    assert json.dumps(res, allow_nan=False)
    df_br = res["df"]
    df_old = old["df"]
    q_bar = res["q_bar"]
    ci_lo = res["ci_95_low"]
    ci_hi = res["ci_95_high"]
    fmi = res["fmi"]
    r_m = res["r_m"]
    assert df_br is not None
    assert math.isfinite(df_br)
    assert df_br > 0.0
    assert df_br <= df_com + 1e-9
    if df_old is not None:
        assert df_br <= df_old + 1e-9
    assert q_bar is not None
    assert ci_lo is not None
    assert ci_hi is not None
    assert ci_lo <= q_bar + 1e-12
    assert q_bar <= ci_hi + 1e-12
    assert fmi is not None
    assert 0.0 <= fmi <= 1.0 + 1e-12
    if r_m is not None:
        assert r_m >= 0.0
        assert math.isfinite(r_m)


def test_pool_rubin_bool_guards_and_posterior_mi_preserves_seed_zero(temp_project_store: Any) -> None:
    """Verify pool_rubin_rules rejects bools/invalid df_com and posterior MI preserves explicit seed=0."""
    import threading

    from fused_engine.export import run_export_job
    from fused_engine.jobs.context import JobContext

    with pytest.raises(ValueError, match="finite"):
        pool_rubin_rules([True, 1.0], [0.1, 0.1])
    with pytest.raises(ValueError, match="non-negative"):
        pool_rubin_rules([1.0, 2.0], [False, 0.1])
    with pytest.raises(ValueError, match="df_com"):
        pool_rubin_rules([1.0, 2.0], [0.1, 0.1], df_com=True)
    with pytest.raises(ValueError, match="df_com"):
        pool_rubin_rules([1.0, 2.0], [0.1, 0.1], df_com=0.0)

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, name VARCHAR)")
    con.executemany("INSERT INTO clusters VALUES (?, ?, ?)", [(f"c{i}", f"u{i}", f"N{i}") for i in range(1, 5)])
    con.execute("CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE)")
    con.execute("INSERT INTO scored_pairs VALUES ('u1', 'u2', 0.6), ('u3', 'u4', 0.4)")
    cfg = temp_project_store.read_config()
    cfg["seed"] = 0
    temp_project_store.write_config(cfg)

    out = run_export_job(
        JobContext(
            "j_mi_seed0",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "mi_s0.parquet",
                "mi_imputations": 3,
            },
            temp_project_store,
            threading.Event(),
        )
    )
    pooled = json.loads(out.with_name(f"{out.name}.rubin_pooled.json").read_text(encoding="utf-8"))
    assert pooled["seed"] == 0
    for key in ("duplicate_rate", "mean_cluster_size"):
        assert pooled[key]["df"] is not None
        assert 0.0 <= pooled[key]["fmi"] <= 1.0
        assert pooled[key]["ci_95_low"] <= pooled[key]["q_bar"] <= pooled[key]["ci_95_high"]
    assert 0.0 <= pooled["duplicate_rate"]["ci_95_low"] <= pooled["duplicate_rate"]["ci_95_high"] <= 1.0


@given(
    raw_edges=st.lists(
        st.tuples(
            st.sampled_from(["u1", "u2", "u3", "u4", "u5"]),
            st.sampled_from(["u1", "u2", "u3", "u4", "u5"]),
            st.floats(min_value=0.05, max_value=0.95, allow_nan=False, allow_infinity=False),
        ),
        min_size=1,
        max_size=10,
    ),
    seed=st.integers(min_value=0, max_value=1000),
)
@settings(max_examples=capped_examples(25), deadline=None)
def test_prop_mi_bidirectional_duplicate_edges_canonical_equivalence(
    raw_edges: list[tuple[str, str, float]], seed: int
) -> None:
    """Property: bidirectional/duplicate scored_pairs produce identical MI edges & clusters as canonical deduplicated pairs."""
    import duckdb

    from fused_engine.export import imputation as imp_mod

    con = duckdb.connect(":memory:")
    try:
        nodes = ["u1", "u2", "u3", "u4", "u5"]
        con.execute("CREATE TABLE mi_nodes (node VARCHAR)")
        con.executemany("INSERT INTO mi_nodes VALUES (?)", [(n,) for n in nodes])
        # Build canonical max-prob edge map
        canon: dict[tuple[str, str], float] = {}
        for u, v, p in raw_edges:
            if u == v:
                continue
            k = (u, v) if u < v else (v, u)
            canon[k] = max(canon.get(k, 0.0), p)

        # (1) Bidirectional + duplicate scored_pairs
        con.execute(
            "CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE)"
        )
        dup_rows = [(u, v, p) for u, v, p in raw_edges] + [(v, u, p) for u, v, p in raw_edges]
        con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?)", dup_rows)
        e_dup = imp_mod._materialize_mi_edges_temp(con, None, None, False, "unique_id", None, "mi_nodes")
        imp_mod._run_mi_components_sql(con, e_dup, seed, "c_dup", "es_dup", "hk_dup")
        res_dup = sorted(con.execute("SELECT node, root FROM c_dup").fetchall())

        # (2) Canonical deduplicated scored_pairs
        con.execute(
            "CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE)"
        )
        if canon:
            con.executemany(
                "INSERT INTO scored_pairs VALUES (?, ?, ?)", [(u, v, p) for (u, v), p in sorted(canon.items())]
            )
        e_can = imp_mod._materialize_mi_edges_temp(con, None, None, False, "unique_id", None, "mi_nodes")
        imp_mod._run_mi_components_sql(con, e_can, seed, "c_can", "es_can", "hk_can")
        res_can = sorted(con.execute("SELECT node, root FROM c_can").fetchall())

        assert res_dup == res_can
    finally:
        con.close()


def test_rubin_barnard_mc_coverage_small_m() -> None:
    """Monte Carlo (R=300): Barnard-Rubin (1999) Student-t 95% CI achieves nominal coverage vs normal 1.96 undercoverage."""
    import random

    trials = 300
    n, n_obs = 15, 7
    n_mis = n - n_obs
    for m_imp in (3, 5):
        rng = random.Random(4200 + m_imp)
        cov_br = 0
        cov_norm = 0
        for _ in range(trials):
            y_obs = [rng.gauss(0.0, 1.0) for _ in range(n_obs)]
            y_bar = sum(y_obs) / n_obs
            ss_obs = sum((y - y_bar) ** 2 for y in y_obs)
            qs: list[float] = []
            us: list[float] = []
            for _ in range(m_imp):
                chi2 = rng.gammavariate(0.5 * (n_obs - 1), 2.0)
                sigma2_star = ss_obs / max(chi2, 1e-12)
                mu_star = rng.gauss(y_bar, math.sqrt(sigma2_star / n_obs))
                y_imp = [rng.gauss(mu_star, math.sqrt(sigma2_star)) for _ in range(n_mis)]
                y_full = y_obs + y_imp
                q_m = sum(y_full) / n
                u_m = sum((y - q_m) ** 2 for y in y_full) / (n * (n - 1))
                qs.append(q_m)
                us.append(u_m)
            pooled = pool_rubin_rules(qs, us, df_com=float(n - 1))
            ci_lo = pooled["ci_95_low"]
            ci_hi = pooled["ci_95_high"]
            q_bar = pooled["q_bar"]
            se = pooled["se"]
            assert ci_lo is not None
            assert ci_hi is not None
            assert q_bar is not None
            assert se is not None
            if ci_lo <= 0.0 <= ci_hi:
                cov_br += 1
            if q_bar - 1.959963984540054 * se <= 0.0 <= q_bar + 1.959963984540054 * se:
                cov_norm += 1
        rate_br = cov_br / trials
        rate_norm = cov_norm / trials
        assert 0.91 <= rate_br <= 0.99
        assert rate_br > rate_norm


def test_posterior_mi_monte_carlo_edge_inclusion_unbiased() -> None:
    """Monte Carlo (R=300): bidirectional/duplicate MI edges include each unordered pair at exact Bernoulli rate p."""
    import duckdb

    from fused_engine.export import imputation as imp_mod

    trials = 300
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE mi_nodes (node VARCHAR); INSERT INTO mi_nodes VALUES ('u1'), ('u2')")
        for idx, p_true in enumerate((0.2, 0.5, 0.8)):
            con.execute(
                "CREATE OR REPLACE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE)"
            )
            # Bidirectional + extra duplicate rows at identical p_true
            con.executemany(
                "INSERT INTO scored_pairs VALUES (?, ?, ?)",
                [("u1", "u2", p_true), ("u2", "u1", p_true), ("u1", "u2", p_true)],
            )
            e_tbl = imp_mod._materialize_mi_edges_temp(con, None, None, False, "unique_id", None, "mi_nodes")
            hits = 0
            for t in range(trials):
                imp_mod._run_mi_components_sql(con, e_tbl, 7000 + idx * 1000 + t, "c_mc", "es_mc", "hk_mc")
                row = con.execute("SELECT COUNT(*) FROM c_mc").fetchone()
                if row is not None and int(row[0]) == 2:
                    hits += 1
            emp_p = hits / trials
            assert abs(emp_p - p_true) < 0.06
    finally:
        con.close()


def test_student_t_975_strict_monotonicity_small_df() -> None:
    """Verify #58 #4: _student_t_975 is strictly decreasing across small and moderate df down to 1e-4."""
    from fused_engine.export import imputation as imp_mod

    dfs = [1e-4, 0.01, 0.1, 0.5, 1.0, 10.0, 100.0]
    ts = [imp_mod._student_t_975(d) for d in dfs]
    assert all(math.isfinite(t) and t > 0.0 for t in ts)
    for i in range(len(ts) - 1):
        assert ts[i] > ts[i + 1], f"Expected t({dfs[i]})={ts[i]} > t({dfs[i + 1]})={ts[i + 1]}"
    assert ts[4] == pytest.approx(12.7062047364, rel=1e-6)
    assert ts[5] == pytest.approx(2.2281388519, rel=1e-6)

    # Small Barnard-Rubin df (u_bar << b_var) stays finite & valid strict JSON
    pooled = pool_rubin_rules([0.2, 0.4], [1e-6, 1e-6], df_com=10.0)
    assert json.dumps(pooled, allow_nan=False)
    assert pooled["df"] is not None
    assert pooled["df"] < 1e-3
    assert pooled["ci_95_low"] is not None
    assert pooled["ci_95_high"] is not None
    assert pooled["ci_95_low"] < 0.2 < 0.4 < pooled["ci_95_high"]


def test_f017_overlapping_fd_groups_with_list_and_struct_columns(temp_project_store: Any) -> None:
    """F-017: Overlapping FD groups containing DuckDB LIST/STRUCT values must not crash preview_golden_records."""
    from fused_engine.export import preview_golden_records
    from fused_engine.schemas import SurvivorshipConfig

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        """
        CREATE TABLE clusters AS
        SELECT 'c1' AS cluster_id, 'u1' AS unique_id, ['alpha', 'beta'] AS tags, {'city': 'Manila', 'code': 1000} AS meta, 'NCR' AS region
        UNION ALL SELECT 'c1', 'u2', ['alpha', 'beta'], {'city': 'Manila', 'code': 1000}, 'CEB'
        UNION ALL SELECT 'c2', 'u3', ['alpha', 'beta'], {'city': 'Manila', 'code': 1000}, 'NCR'
        UNION ALL SELECT 'c3', 'u4', ['alpha', 'beta'], {'city': 'Manila', 'code': 1000}, 'NCR'
        UNION ALL SELECT 'c4', 'u5', ['gamma'], {'city': 'Cebu', 'code': 6000}, 'CEB'
        """
    )
    surv = SurvivorshipConfig(enabled=True, default_strategy="fd_mpd", fd_groups=[["tags", "meta"], ["meta", "region"]])
    res = preview_golden_records(con, temp_project_store, surv, limit=5)
    by_cid = {item["cluster_id"]: item["golden_record"] for item in res["preview"]}
    assert by_cid["c1"]["tags"] == ["alpha", "beta"]
    assert by_cid["c1"]["meta"] == {"city": "Manila", "code": 1000}
    assert by_cid["c1"]["region"] == "NCR"


def test_imputation_betacf_and_tail_precision_boundaries() -> None:
    """Verify _betacf 200-step loop, _reg_inc_beta branch threshold, and _student_t_two_sided_tail asymptotics."""
    from fused_engine.export import imputation as imp_mod

    assert imp_mod._betacf(1.0, 3.0, 0.5) == pytest.approx(14.0 / 3.0, rel=1e-12)
    assert imp_mod._betacf(1e6, 1e6, 0.5) == pytest.approx(1773.5630881520221, rel=1e-12)

    assert imp_mod._reg_inc_beta(1e6, 1e6, 0.5) == pytest.approx(0.4996871529632122, abs=1e-9)
    assert imp_mod._reg_inc_beta(1e6, 1e6, 0.4999) == pytest.approx(0.38864881915702637, abs=1e-9)
    assert imp_mod._reg_inc_beta(1e6, 1e6, 0.5001) == pytest.approx(0.6113511808429737, abs=1e-9)
    assert imp_mod._reg_inc_beta(1e6, 2e6, 0.333) == pytest.approx(0.11032284003810118, abs=1e-9)
    assert imp_mod._reg_inc_beta(1e6, 2e6, 0.334) == pytest.approx(0.9928335645124943, abs=1e-9)

    assert imp_mod._student_t_two_sided_tail(2.0, 0.5) == pytest.approx(2.0 / 3.0, abs=1e-13)
    assert imp_mod._student_t_two_sided_tail(2.0, -0.5) == 1.0
    assert imp_mod._student_t_two_sided_tail(1e-320, 1e6 + 0.5) == 1.0
    assert imp_mod._student_t_two_sided_tail(1e-320, 1e6) == 0.0
    assert imp_mod._student_t_two_sided_tail(1e-313, 500_000.0) == 0.0
    assert imp_mod._student_t_two_sided_tail(4.0, 2e6) == pytest.approx(
        imp_mod._reg_inc_beta(2.0, 0.5, 4.0 / (4.0 + 4e12)), abs=1e-16
    )
    assert imp_mod._student_t_two_sided_tail(1.0, 1.01e6) == pytest.approx(6.303166063042265e-07, rel=1e-13)
    assert imp_mod._student_t_975(9_999_999.5) > imp_mod._Z_975
    assert imp_mod._student_t_975(1e8) == imp_mod._Z_975


def test_imputation_rubin_validation_and_underflow_bet_raw() -> None:
    """Verify length-mismatch > m, negative df_com, and b_var==0 returning bet_raw==0.0."""
    with pytest.raises(ValueError, match="equal length"):
        pool_rubin_rules([1.0, 2.0], [0.1, 0.1, 0.1])
    with pytest.raises(ValueError, match="df_com"):
        pool_rubin_rules([1.0, 2.0], [0.1, 0.1], df_com=-1.0)
    r_under = pool_rubin_rules([0.0, 1e-165], [1.0, 1.0])
    assert r_under["b_var"] == 0.0
    assert r_under["t_var"] == 1.0


def test_survivorship_helpers_kwonly_meta_sources_and_coerce(temp_project_store: Any) -> None:
    """Verify survivorship meta cols, ordering SQL, source resolution, prefix detection, and _coerce_arrow_col."""
    from fused_engine.export import preview_golden_records
    from fused_engine.export import survivorship as surv_mod
    from fused_engine.schemas import SurvivorshipConfig

    assert "record_id" in surv_mod._survivorship_meta_cols("record_id")
    assert surv_mod._survivorship_meta_cols("") == surv_mod._survivorship_meta_cols(None)
    assert surv_mod._deterministic_cluster_order_sql(["name"]) == ""
    assert surv_mod._deterministic_cluster_order_sql(["cluster_id", "name"]) == ' ORDER BY "cluster_id"'

    assert surv_mod._coerce_arrow_col([None, None, None]) == [None, None, None]
    assert surv_mod._coerce_arrow_col([1, 2.5, None]) == [1, 2.5, None]
    assert surv_mod._coerce_arrow_col([1, "x", None]) == ["1", "x", None]
    assert surv_mod._coerce_arrow_col([{"a": 1}, {"a": 2}]) == [{"a": 1}, {"a": 2}]

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE custom_alpha (record_id VARCHAR, __hidden VARCHAR, name VARCHAR)")
    con.execute("INSERT INTO custom_alpha VALUES ('1', 'x', 'Ada')")
    con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR)")
    con.execute(
        "INSERT INTO clusters VALUES ('c1', 'a:1', 's1'), ('c2', 'b:2', NULL), ('c3', 'c:3', ''), ('c4', 'd:4', 's2')"
    )

    cfg_src: dict[str, Any] = {"sources": ["bad", {"name": ""}, {"name": "s1"}, {"name": "s1"}]}
    assert surv_mod._available_sources_from_cfg_and_table(con, cfg_src, "clusters", ["source_dataset"]) == ["s1", "s2"]
    in_tbls = surv_mod._resolve_survivorship_input_tables(
        con, {"sources": ["bad", {"name": ""}, {"name": "alpha", "table": "custom_alpha"}]}
    )
    assert in_tbls["alpha"] == "custom_alpha"

    assert surv_mod._clusters_has_prefixed_uids(con, "clusters", "unique_id", {}, {}) is False
    assert surv_mod._clusters_has_prefixed_uids(con, "clusters", "unique_id", {"a": "custom_alpha"}, {}) is False
    assert surv_mod._clusters_use_composite_keys(con, "clusters", {}, None, {}, "unique_id") is True

    cols, attrs, grouped = surv_mod._group_cluster_rows(
        cur=con, tbl="clusters", cluster_ids=["c1"], uid_col="unique_id"
    )
    assert cols == ["cluster_id", "unique_id", "source_dataset"]
    assert attrs == []
    assert len(grouped["c1"]) == 1

    # 11 clusters -> default preview limit=10
    con.execute(
        "CREATE OR REPLACE TABLE clusters AS SELECT 'c' || printf('%02d', i) AS cluster_id, 'u' || i::VARCHAR AS unique_id, 'N' || i::VARCHAR AS name FROM range(11) t(i)"
    )
    prev = preview_golden_records(cur=con, store=temp_project_store, surv_cfg=SurvivorshipConfig(enabled=True))
    assert len(prev["preview"]) == 10


def test_survivorship_chunk_boundaries_and_fd_singleton_count(
    temp_project_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify FD singleton count initialization, req_cols extra_work exclusion, and 1,000-cluster chunk boundaries."""
    from fused_engine import sqlutil as su
    from fused_engine.export import survivorship as surv_mod
    from fused_engine.schemas import SurvivorshipConfig

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR, zip VARCHAR, city VARCHAR)"
    )
    con.execute("INSERT INTO clusters VALUES ('c1', 'u1', 'a', '10001', 'NYC'), ('c2', 'u2', 'b', '90210', 'LA')")
    cfg = temp_project_store.read_config()
    cfg["survivorship"] = SurvivorshipConfig(
        enabled=True, default_strategy="fd_mpd", fd_groups=[["zip", "city"]]
    ).model_dump(mode="json")
    temp_project_store.write_config(cfg)

    tmp_fd, meta_fd = surv_mod._materialize_golden_records_temp(con, temp_project_store, None, False, None)
    assert meta_fd["golden_clusters_count"] == 2
    su.drop_rel(con, tmp_fd)

    seen_work_cols: list[list[str]] = []
    orig_work = surv_mod._build_golden_work_table

    def _spy_work(
        cur: Any, eff_tbl: str, base_tbl: str, work_cols: list[str], uid_col: str, *, only_multi: bool
    ) -> tuple[str, int]:
        seen_work_cols.append(list(work_cols))
        return orig_work(
            cur=cur, eff_tbl=eff_tbl, base_tbl=base_tbl, work_cols=work_cols, uid_col=uid_col, only_multi=only_multi
        )

    monkeypatch.setattr(surv_mod, "_build_golden_work_table", _spy_work)
    cfg["survivorship"] = SurvivorshipConfig(
        enabled=True, default_strategy="source_priority", source_priority=["a", "b"]
    ).model_dump(mode="json")
    temp_project_store.write_config(cfg)
    tmp_req, _ = surv_mod._materialize_golden_records_temp(con, temp_project_store, None, False, ["city"])
    assert seen_work_cols == [["city", "unique_id", "source_dataset"]]
    su.drop_rel(con, tmp_req)

    # 1,001 multi-record clusters -> exact chunk bounds (1, 1000) and (1001, 1001)
    con.execute(
        """
        CREATE OR REPLACE TABLE clusters AS
        SELECT 'mc_' || printf('%04d', i) AS cluster_id, 'u_' || (2 * i)::VARCHAR AS unique_id, 'a' AS source_dataset, 'N_' || i::VARCHAR AS name FROM range(1001) t(i)
        UNION ALL
        SELECT 'mc_' || printf('%04d', i) AS cluster_id, 'u_' || (2 * i + 1)::VARCHAR AS unique_id, 'b' AS source_dataset, 'N_' || i::VARCHAR AS name FROM range(1001) t(i)
        """
    )
    chunk_bounds: list[tuple[int, int]] = []
    orig_chunk = surv_mod._resolve_golden_chunk

    def _spy_chunk(*args: Any, **kwargs: Any) -> tuple[list[dict[str, Any]], int]:
        chunk_bounds.append((int(args[7]), int(args[8])))
        return orig_chunk(*args, **kwargs)

    monkeypatch.setattr(surv_mod, "_resolve_golden_chunk", _spy_chunk)
    tmp_1001, meta_1001 = surv_mod._materialize_golden_records_temp(con, temp_project_store, None, False, None)
    assert meta_1001["golden_clusters_count"] == 1001
    assert chunk_bounds == [(1, 1000), (1001, 1001)]
    su.drop_rel(con, tmp_1001)


def test_imputation_z975_tail_and_gibbs_sweeps_kills() -> None:
    """Kill imputation.py mutants in _Z_975, _student_t_two_sided_tail, _validate_rubin_inputs >256, and Gibbs sweeps/w0."""
    from fused_engine.export import imputation as imp_mod

    assert imp_mod._student_t_975(None) == pytest.approx(1.959963984540054)
    assert imp_mod._student_t_975(1e7) == pytest.approx(1.959963984540054)

    assert imp_mod._student_t_two_sided_tail(10.0, 2e6) == pytest.approx(
        imp_mod._reg_inc_beta(5.0, 0.5, 10.0 / (10.0 + 4e12)), rel=1e-12
    )
    exp_small_df = math.exp(
        math.lgamma(0.5e-6 + 0.5)
        - math.lgamma(0.5e-6 + 1.0)
        - 0.5 * math.log(math.pi)
        + 0.5e-6 * (math.log(1e-6) - 2.0 * math.log(2e6) - math.log1p(1e-6 / 4e12))
    )
    assert imp_mod._student_t_two_sided_tail(1e-6, 2e6) == pytest.approx(exp_small_df, rel=1e-13)

    exp_log1p = math.exp(
        math.lgamma(50.5)
        - math.lgamma(51.0)
        - 0.5 * math.log(math.pi)
        + 50.0 * (math.log(100.0) - 2.0 * math.log(1.1e7) - math.log1p(100.0 / 1.21e14))
    )
    assert imp_mod._student_t_two_sided_tail(100.0, 1.1e7) == pytest.approx(exp_log1p, rel=1e-14)

    pooled_257 = pool_rubin_rules([1.0] * 257, [0.5] * 257)
    assert pooled_257["q_bar"] == pytest.approx(1.0)

    p3 = imp_mod._gibbs_sample_component_partition([("a", "b", 0.6), ("b", "c", 0.6), ("a", "c", 0.6)], 0, "a")
    assert p3 == [("a", "a"), ("b", "a")]
    p4 = imp_mod._gibbs_sample_component_partition(
        [("a", "b", 0.6), ("b", "c", 0.6), ("c", "d", 0.6), ("a", "d", 0.6)], 2, "a"
    )
    assert p4 == [("a", "a"), ("b", "a"), ("c", "c"), ("d", "c")]


def test_imputation_gibbs_unobs_logs_msn2_and_k1_estimands() -> None:
    """Kill imputation.py mutants in _gibbs_choose_cluster unobs/logs, m_sn<=2, and k==1 size_var."""
    import random

    import duckdb

    from fused_engine.export import imputation as imp_mod

    class _FixedRng(random.Random):
        def __init__(self, r: float) -> None:
            super().__init__(0)
            self._r = r

        def random(self) -> float:
            return self._r

    w_c_unobs = math.exp(5.0)
    w_mid = (w_c_unobs + 0.5 * 1.0) / (w_c_unobs + 1.0)
    assert imp_mod._gibbs_choose_cluster(
        0, [1, 1], [{1: 5.0}, {0: 5.0}], [{1: 2}, {0: 2}], [0, 1], {1: 1}, -2.0, _FixedRng(w_mid)
    ) == ("new", -1)

    ws_exact = math.exp(-0.2 + 2.0 * math.log(2.0))
    wc_sm = math.exp(-2.0)
    wtot = wc_sm + ws_exact + 1.0
    assert imp_mod._gibbs_choose_cluster(
        0,
        [1, 1, 2, 2],
        [{1: -2.0}, {0: -2.0}, {}, {}],
        [{1: 1}, {0: 1}, {}, {}],
        [0, 1, 2, 3],
        {1: 1, 2: 2, 3: 2},
        -0.1,
        _FixedRng((wc_sm + 0.65 * ws_exact) / wtot),
    ) == ("sz", [2, 3])

    part_2sn = imp_mod._gibbs_sample_component_partition(
        [("u1", "u2", 1.0), ("u3", "u4", 1.0), ("u2", "u3", 0.99)], 7, "u1"
    )
    assert dict(part_2sn) == {"u1": "u1", "u2": "u1", "u3": "u3", "u4": "u3"}

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TEMP TABLE comp_k1 (node VARCHAR, root VARCHAR); INSERT INTO comp_k1 VALUES ('u1', 'u1'), ('u2', 'u1'), ('u3', 'u1')"
        )
        assert imp_mod._mi_imputation_estimands_sql(con, "comp_k1", 3) == pytest.approx((2.0 / 3.0, 0.0, 3.0, 0.0, 1))
    finally:
        con.close()


def test_imputation_mi_seed_df_mv_canon_and_lower_pfx(temp_project_store: Any) -> None:
    """Kill imputation.py mutants in seed+m, mean_k //, raw_mv, src_canon_map, and lower_pfx."""
    import threading

    from fused_engine.export import imputation as imp_mod
    from fused_engine.export import run_export_job
    from fused_engine.jobs.context import JobContext

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, name VARCHAR)")
    con.execute("INSERT INTO clusters VALUES ('c1', 'u1', 'A'), ('c2', 'u2', 'B')")
    con.execute("CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE)")
    con.execute("INSERT INTO scored_pairs VALUES ('u1', 'u2', 0.5)")
    cfg = temp_project_store.read_config()
    cfg["seed"] = 1
    temp_project_store.write_config(cfg)

    out_s7 = run_export_job(
        JobContext(
            "j_mi_s7",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "mi_s7.parquet",
                "mi_imputations": 3,
            },
            temp_project_store,
            threading.Event(),
        )
    )
    con.execute("CREATE TEMP TABLE mi_n (node VARCHAR); INSERT INTO mi_n VALUES ('u1'), ('u2')")
    e_tbl = imp_mod._materialize_mi_edges_temp(con, temp_project_store, None, False, "unique_id", None, "mi_n")
    exp_imps: dict[int, int] = {}
    for m_idx in (1, 2, 3):
        imp_mod._run_mi_components_sql(con, e_tbl, 1 + m_idx, "c_ref", "es_ref", "hk_ref")
        exp_imps[m_idx] = 1 if con.execute("SELECT COUNT(*) FROM c_ref").fetchone() == (2,) else 2
    got_imps = {
        int(r[0]): r[1]
        for r in con.execute(
            f"SELECT imputation_id, COUNT(DISTINCT cluster_id) FROM read_parquet('{out_s7.as_posix()}') GROUP BY 1"
        ).fetchall()
    }
    assert got_imps == exp_imps == {1: 1, 2: 2, 3: 1}

    pooled_s7 = json.loads(out_s7.with_name(f"{out_s7.name}.rubin_pooled.json").read_text(encoding="utf-8"))
    assert pooled_s7["mean_cluster_size"]["df"] == pytest.approx(1.0 / 3.0)

    # raw_mv="v0002" must select v0002 scored_v0002 (p=1.0), NOT fall back to v0001 (p=0.0)
    con.execute("DROP TABLE scored_pairs")
    con.execute(
        "CREATE TABLE scored_v0001 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE); INSERT INTO scored_v0001 VALUES ('u1', 'u2', 0.0)"
    )
    con.execute(
        "CREATE TABLE scored_v0002 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE); INSERT INTO scored_v0002 VALUES ('u1', 'u2', 1.0)"
    )
    con.execute("CREATE TABLE clusters_v0002 AS SELECT cluster_id, unique_id, name FROM clusters")
    out_v2 = run_export_job(
        JobContext(
            "j_mi_v2_only",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "mi_v2_only.parquet",
                "model_version": "v0002",
                "mi_imputations": 2,
            },
            temp_project_store,
            threading.Event(),
        )
    )
    pooled_v2 = json.loads(out_v2.with_name(f"{out_v2.name}.rubin_pooled.json").read_text(encoding="utf-8"))
    assert pooled_v2["duplicate_rate"]["q_bar"] == pytest.approx(0.5)

    # Composite uppercase prefix + source_canon_map
    con.execute("DROP TABLE scored_v0001; DROP TABLE scored_v0002; DROP TABLE clusters_v0002")
    con.execute("CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, name VARCHAR)")
    con.execute("INSERT INTO clusters VALUES ('c1', 'SRC_A:u1', 'Alice'), ('c2', 'SRC_B:u2', 'Alicia')")
    con.execute(
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_probability DOUBLE)"
    )
    con.execute("INSERT INTO scored_pairs VALUES ('SRC_A', 'u1', 'SRC_B', 'u2', 1.0)")
    cfg["link_mode"] = "link_only"
    cfg["sources"] = [{"name": "src_a"}, {"name": "src_b"}]
    temp_project_store.write_config(cfg)
    out_pfx = run_export_job(
        JobContext(
            "j_mi_pfx",
            "export",
            {
                "export_type": "posterior_mi",
                "format": "parquet",
                "destination_path": "mi_pfx.parquet",
                "mi_imputations": 2,
            },
            temp_project_store,
            threading.Event(),
        )
    )
    pooled_pfx = json.loads(out_pfx.with_name(f"{out_pfx.name}.rubin_pooled.json").read_text(encoding="utf-8"))
    assert pooled_pfx["duplicate_rate"]["q_bar"] == pytest.approx(0.5)


def test_survivorship_sources_enrich_coerce_conflicts_and_chunk_1000(
    temp_project_store: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kill survivorship.py mutants in _available_sources, _resolve_survivorship_input_tables, _build_source_enrich_branches, _coerce_arrow_col, conflicts, and max_rk==1000."""
    from fused_engine import sqlutil as su
    from fused_engine.export import survivorship as surv_mod
    from fused_engine.schemas import SurvivorshipConfig

    con = temp_project_store.get_duckdb_connection()
    assert surv_mod._available_sources_from_cfg_and_table(con, {"sources": [{"name": "cfg_only"}]}, None, ()) == [
        "cfg_only"
    ]

    con.execute(
        "CREATE TABLE src_az (a_id VARCHAR, __hidden VARCHAR, z_attr VARCHAR); INSERT INTO src_az VALUES ('1', 'h', 'Z')"
    )
    _, attrs_az = surv_mod._build_source_enrich_branches(
        con, {"unique_id_column_name": "a_id"}, {"az": "src_az"}, use_comp=False, src_canon_map={}
    )
    assert attrs_az == ["z_attr"]

    con.execute("CREATE TABLE src_b2 (unique_id VARCHAR, name VARCHAR); INSERT INTO src_b2 VALUES ('2', 'Bob')")
    con.execute(
        "CREATE OR REPLACE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'AZ:1'), ('c1', 'B2:2')"
    )
    con.execute(
        "CREATE TABLE scored_v0001 (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR); INSERT INTO scored_v0001 VALUES ('az', '1', 'b2', '2')"
    )
    cfg_enr = {
        "sources": [
            {"name": "az", "table": "src_az", "unique_id_column_name": "a_id"},
            {"name": "b2", "table": "src_b2"},
        ],
        "link_mode": "link_only",
    }
    temp_project_store.write_config(cfg_enr)
    with surv_mod._enriched_clusters_relation(con, temp_project_store, "clusters", cfg_enr, None) as (eff_tbl, _):
        got_vals = con.execute(f"SELECT z_attr, name FROM {eff_tbl} ORDER BY unique_id").fetchall()
    assert got_vals == [("Z", None), (None, "Bob")]

    assert surv_mod._coerce_arrow_col([1, 2.5, "x"]) == ["1", "2.5", "x"]

    con.execute(
        "CREATE OR REPLACE TEMP TABLE _gw_conf (__cid VARCHAR, name VARCHAR, __cid_rk BIGINT); INSERT INTO _gw_conf VALUES ('c1', 'Alice', 1), ('c1', 'Bob', 1)"
    )
    _, conf_n = surv_mod._resolve_golden_chunk(
        con, "_gw_conf", ["name"], ["name"], "unique_id", SurvivorshipConfig(enabled=True), {}, 1, 1, False
    )
    assert conf_n == 1

    con.execute(
        """
        CREATE OR REPLACE TABLE clusters AS
        SELECT 'mc_' || printf('%04d', i) AS cluster_id, 'u_' || (2 * i)::VARCHAR AS unique_id, 'a' AS source_dataset, 'N_' || i::VARCHAR AS name FROM range(1000) t(i)
        UNION ALL
        SELECT 'mc_' || printf('%04d', i) AS cluster_id, 'u_' || (2 * i + 1)::VARCHAR AS unique_id, 'b' AS source_dataset, 'N_' || i::VARCHAR AS name FROM range(1000) t(i)
        """
    )
    temp_project_store.write_config({"survivorship": SurvivorshipConfig(enabled=True).model_dump(mode="json")})
    bounds_1000: list[tuple[int, int]] = []
    orig_chunk = surv_mod._resolve_golden_chunk

    def _spy_chunk_1000(*args: Any, **kwargs: Any) -> tuple[list[dict[str, Any]], int]:
        bounds_1000.append((int(args[7]), int(args[8])))
        return orig_chunk(*args, **kwargs)

    monkeypatch.setattr(surv_mod, "_resolve_golden_chunk", _spy_chunk_1000)
    tmp_1000, meta_1000 = surv_mod._materialize_golden_records_temp(con, temp_project_store, None, False, None)
    assert meta_1000["golden_clusters_count"] == 1000
    assert bounds_1000 == [(1, 1000)]
    su.drop_rel(con, tmp_1000)
