"""Unit and Hypothesis property tests for Medoid-First Unary-FD MPD survivorship and Rubin's Rules pooling."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fused_engine.export import pool_rubin_rules, resolve_golden_record_fd_mpd


def test_resolve_golden_record_preserves_clean_fd_valid_medoid() -> None:
    # Arrange
    columns = ("postcode", "city", "region")
    records: list[dict[str, str | None]] = [{"postcode": "10001", "city": "New York", "region": "NY"}, {"postcode": "10001", "city": "New York", "region": None}, {"postcode": "90210", "city": "Beverly Hills", "region": "CA"}]
    valid_fd_tuples = [("10001", "New York", "NY"), ("90210", "Beverly Hills", "CA")]

    # Act
    golden = resolve_golden_record_fd_mpd(records, columns, valid_fd_tuples=valid_fd_tuples)

    # Assert
    assert golden == {"postcode": "10001", "city": "New York", "region": "NY"}


def test_resolve_golden_record_prevents_franken_record_on_postcode_city_region() -> None:
    # Arrange: column-wise majority voting would emit invalid ("10001", "New York", "CA").
    columns = ("postcode", "city", "region")
    records: list[dict[str, str | None]] = [{"postcode": "10001", "city": "New York", "region": "CA"}, {"postcode": "10001", "city": "Brooklyn", "region": "NY"}, {"postcode": "90210", "city": "New York", "region": "CA"}]
    valid_fd_tuples = [("10001", "New York", "NY"), ("90210", "Beverly Hills", "CA")]

    # Act
    golden = resolve_golden_record_fd_mpd(records, columns, valid_fd_tuples=valid_fd_tuples)

    # Assert
    assert tuple(golden[c] for c in columns) in valid_fd_tuples
    assert golden == {"postcode": "10001", "city": "New York", "region": "NY"}


def test_resolve_golden_record_repairs_medoid_with_null_using_fd_mpd() -> None:
    # Arrange
    columns = ("postcode", "city", "region")
    records: list[dict[str, str | None]] = [{"postcode": "90210", "city": "Beverly Hills", "region": None}, {"postcode": "90210", "city": "Beverly Hills", "region": None}, {"postcode": "10001", "city": "New York", "region": "NY"}]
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
    records: list[dict[str, str | None]] = [{"a": "x", "b": None}, {"a": "x", "b": "y"}, {"a": "z", "b": "w"}, {"a": "q", "b": "w"}]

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
        resolve_golden_record_fd_mpd([{"postcode": "10001", "city": None}], ("postcode", "city"), valid_fd_tuples=[("10001",)])


def test_resolve_golden_record_nested_list_struct_and_canonical_tie_break() -> None:
    """Verify W3-S2-09 LIST/STRUCT/set/bytearray hashability and W3-S3-05 order-independent canonical tie-breaking."""
    cols = ("tags", "meta", "raw_set", "buf")
    r_a: dict[str, Any] = {"tags": ["b", "c"], "meta": {"z": 2, "a": [1]}, "raw_set": {"y", "x"}, "buf": bytearray(b"zz")}
    r_b: dict[str, Any] = {"tags": ["a", "b"], "meta": {"a": [1], "z": 1}, "raw_set": {"x", "y"}, "buf": bytearray(b"aa")}
    r_null: dict[str, Any] = {"tags": ["a", "b"], "meta": None, "raw_set": {"x", "y"}, "buf": None}

    # Exact symmetric tie between r_a and r_b -> canonical serialized representation picks r_b regardless of input order.
    assert resolve_golden_record_fd_mpd([r_a, r_b], cols) == r_b
    assert resolve_golden_record_fd_mpd([r_b, r_a], cols) == r_b

    # Null-fill and FD-tuple repair with nested LIST/STRUCT values and tied FD candidates.
    g_fill = resolve_golden_record_fd_mpd([r_null, r_null, r_a, r_b], ("tags", "meta"))
    assert g_fill == {"tags": ["a", "b"], "meta": {"a": [1], "z": 1}}

    fds = [(["a", "b"], {"k": "zeta"}), (["a", "b"], {"k": "alpha"})]
    assert resolve_golden_record_fd_mpd([{"tags": ["a", "b"], "meta": None}], ("tags", "meta"), valid_fd_tuples=fds) == {"tags": ["a", "b"], "meta": {"k": "alpha"}}
    assert resolve_golden_record_fd_mpd([{"tags": ["a", "b"], "meta": None}], ("tags", "meta"), valid_fd_tuples=list(reversed(fds))) == {"tags": ["a", "b"], "meta": {"k": "alpha"}}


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


_CELL_STRAT: st.SearchStrategy[Any] = st.one_of(st.none(), st.sampled_from(["a", "b", "c"]), st.lists(st.sampled_from(["x", "y"]), max_size=2), st.dictionaries(st.sampled_from(["k1", "k2"]), st.integers(0, 3), max_size=2))


@given(
    records=st.lists(st.fixed_dictionaries({"c1": _CELL_STRAT, "c2": _CELL_STRAT}), min_size=1, max_size=6),
    fd_tuples=st.one_of(st.none(), st.lists(st.tuples(_CELL_STRAT, _CELL_STRAT), min_size=1, max_size=5)),
    perm_seed=st.integers(0, 1000),
)
@settings(max_examples=40, deadline=None)
def test_prop_resolve_golden_record_permutation_invariance_and_fd_validity(records: list[dict[str, Any]], fd_tuples: list[tuple[Any, Any]] | None, perm_seed: int) -> None:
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


@given(pairs=st.lists(st.tuples(st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False), st.floats(min_value=0.0, max_value=1e4, allow_nan=False, allow_infinity=False)), min_size=2, max_size=10))
@settings(max_examples=40, deadline=None)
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
