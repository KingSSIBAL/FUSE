"""Unit tests for PH legal-form seeds, DBA boilerplate stripping, and transactions memo preset."""

from __future__ import annotations

import csv
import hashlib
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import pytest
import sqlglot
from sqlglot import exp

import fused_engine.presets as presets_mod
from fused_engine.libraries import SynonymStore, compile_synonym_replace_sql
from fused_engine.normalize.compiler import NON_SPILLABLE_FUNCS
from fused_engine.normalize.dba import STRIP_DBA_ALIASES, STRIP_DBA_STEP, compile_strip_dba_sql
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.settings import compile_settings_dict
from fused_engine.sqlutil import register_sql_macros
from tests.conftest import capped_examples

if TYPE_CHECKING:
    from fused_engine.storage.store import ProjectStore

_REPO_ROOT = Path(__file__).resolve().parents[3]


def test_company_legal_forms_pins_sha256_and_lf_bytes() -> None:
    """Verify regenerated company_legal_forms.csv uses LF bytes, has 28 entries, and matches pins.toml."""
    # Arrange
    csv_path = _REPO_ROOT / "resources" / "libraries" / "seed" / "company_legal_forms.csv"
    pins = tomllib.loads((_REPO_ROOT / "tools" / "pins.toml").read_text(encoding="utf-8"))["libraries"]

    # Act
    raw = csv_path.read_bytes()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        terms = [row["term"] for row in csv.DictReader(f)]

    # Assert
    assert b"\r\n" not in raw
    assert hashlib.sha256(raw).hexdigest() == pins["resources/libraries/seed/company_legal_forms.csv"]
    assert len(terms) == 28
    assert {"corp", "inc", "llc", "ltd", "pty ltd", "opc", "phils", "enterprises", "holdings", "gen mdse"}.issubset(
        terms
    )
    assert {"const", "mktg", "trdg", "mfg", "branch"}.issubset(terms)


@pytest.mark.parametrize(
    ("raw_text", "expected_text"),
    [
        ("ACME O.P.C.", "ACME One Person Corporation"),
        ("ACME ONE PERSON CORP", "ACME One Person Corporation"),
        ("ACME PHILS.", "ACME Philippines"),
        ("ACME PHIL", "ACME Philippines"),
        ("ACME ENT.", "ACME Enterprises"),
        ("ACME HLDGS.", "ACME Holdings"),
        ("ACME GEN. MDSE.", "ACME General Merchandise"),
        ("ACME GEN MERCHANDISE", "ACME General Merchandise"),
        ("ACME CONSTR.", "ACME Construction"),
        ("ACME MKTG.", "ACME Marketing"),
        ("ACME TRDG.", "ACME Trading"),
        ("ACME MFTG", "ACME Manufacturing"),
        ("ACME BRCH", "ACME Branch"),
        ("ACME CORP", "ACME Corporation"),
        (
            "ACME GEN. MDSE. & CONST. CORP. (PHILS.)",
            "ACME General Merchandise & Construction Corporation (Philippines)",
        ),
    ],
)
def test_ph_legal_forms_synonym_store_and_duckdb_replacement(
    temp_project_store: ProjectStore, raw_text: str, expected_text: str
) -> None:
    """Verify PH legal-form variants replace to canonical forms via SynonymStore and DuckDB SQL."""
    # Arrange
    store = SynonymStore(temp_project_store)
    store.seed_default_libraries()
    mapping = store.get_canonical_mapping("company_suffixes")
    sql_expr = compile_synonym_replace_sql("raw_name", mapping)
    con = duckdb.connect(":memory:")
    register_sql_macros(con)

    # Act
    try:
        row = con.execute(f"SELECT {sql_expr} FROM (SELECT ? AS raw_name)", [raw_text]).fetchone()
    finally:
        con.close()

    # Assert
    assert row == (expected_text,)


def test_dba_constants_and_spillable_sqlglot_ast() -> None:
    """Verify DBA constants and confirm compiled SQL uses only spillable functions."""
    # Arrange
    expr_sql = compile_strip_dba_sql('"company_name"')

    # Act
    parsed = sqlglot.parse_one(expr_sql, read="duckdb")
    funcs = [(f.name if isinstance(f, exp.Anonymous) else f.sql_name()).lower() for f in parsed.find_all(exp.Func)]
    non_spill = parsed.find(exp.AggFunc, exp.Pivot, exp.ArraySort, exp.ArrayFilter, exp.Transform)

    # Assert
    assert STRIP_DBA_STEP == "strip_dba_boilerplate"
    assert STRIP_DBA_ALIASES == ("strip_dba", "dba_strip")
    assert non_spill is None
    assert not any(bad in fn for fn in funcs for bad in NON_SPILLABLE_FUNCS)


@pytest.mark.parametrize(
    ("raw_name", "expected_name"),
    [
        ("ACME CORP, DOING BUSINESS UNDER THE NAME AND STYLE OF ACME MART", "ACME CORP"),
        ("ACME CORP; doing business under the name of ACME MART", "ACME CORP"),
        ("ACME CORP - DOING BUSINESS UNDER THE STYLE OF ACME MART", "ACME CORP"),
        ("ACME CORP (DOING BUSINESS UNDER ACME MART)", "ACME CORP"),
        ("ACME CORP DOING BUSINESS AS ACME MART", "ACME CORP"),
        ("ACME CORP, D.B.A. ACME MART", "ACME CORP"),
        ("ACME CORP DBA ACME MART", "ACME CORP"),
        ("ACME CORP (DBA) ACME MART", "ACME CORP"),
        ("ACME CORP TRADING AS ACME MART", "ACME CORP"),
        ("ACME CORP, T/A ACME MART", "ACME CORP"),
        ("ACME CORP., DBA ACME MART", "ACME CORP."),
        ("ACME CORP DBA. ACME MART", "ACME CORP"),
        ("ACME (PHILS.) INC. (T/A ACME)", "ACME (PHILS.) INC."),
        ("ABC CORP\nDBA XYZ\nMORE", "ABC CORP"),
        ("D.B.A.C. CORP", "D.B.A.C. CORP"),
        ("ALPHA TRADING CORP", "ALPHA TRADING CORP"),
        ("ABC TRADING ASSOCIATES", "ABC TRADING ASSOCIATES"),
        ("ACME (PHILS.), INC.", "ACME (PHILS.), INC."),
        ("DBA Consulting LLC", "DBA Consulting LLC"),
        ("T/A Logistics Inc", "T/A Logistics Inc"),
        ("Trading As Partners", "Trading As Partners"),
        ("D.B.A. Holdings Inc", "D.B.A. Holdings Inc"),
        ("   DBA Consulting LLC", "DBA Consulting LLC"),
        ("Acme / DBA Widget Co", "Acme"),
        ("", ""),
        (None, None),
    ],
)
def test_compile_strip_dba_sql_variants_and_non_dba_preservation(
    raw_name: str | None, expected_name: str | None
) -> None:
    """Verify DBA stripper removes PH/SEC boilerplate while leaving normal names intact."""
    # Arrange
    sql_expr = compile_strip_dba_sql("raw_name", params={})
    con = duckdb.connect(":memory:")

    # Act
    try:
        row = con.execute(f"SELECT {sql_expr} FROM (SELECT CAST(? AS VARCHAR) AS raw_name)", [raw_name]).fetchone()
    finally:
        con.close()

    # Assert
    assert row == (expected_name,)


def test_prop_strip_dba_idempotence_and_prefix_preservation() -> None:
    """Property (Hypothesis): strip_dba is idempotent, preserves leading DBA/T/A names, and keeps non-empty prefixes."""
    from hypothesis import given, settings
    from hypothesis import strategies as st

    sql_expr = compile_strip_dba_sql("raw_name")
    con = duckdb.connect(":memory:")
    try:

        def _run_dba(s: str) -> str:
            row = con.execute(f"SELECT {sql_expr} FROM (SELECT CAST(? AS VARCHAR) AS raw_name)", [s]).fetchone()
            assert row is not None
            return str(row[0])

        @given(
            prefix_words=st.lists(
                st.sampled_from(
                    ["ACME", "GLOBAL", "PACIFIC", "TECH", "HOLDINGS", "GROUP", "SOLUTIONS", "CORP", "MANILA"]
                ),
                min_size=1,
                max_size=3,
            ),
            sep=st.sampled_from([" ", ", ", " - ", " / ", "; ", " ("]),
            marker=st.sampled_from(["DBA", "D.B.A.", "d/b/a", "T/A", "Trading As", "Doing Business As"]),
            suffix=st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ", min_size=1, max_size=12),
        )
        @settings(max_examples=capped_examples(40), deadline=None)
        def _check(prefix_words: list[str], sep: str, marker: str, suffix: str) -> None:
            prefix = " ".join(prefix_words)
            full = f"{prefix}{sep}{marker} {suffix}"
            once = _run_dba(full)
            twice = _run_dba(once)
            assert twice == once
            assert once == prefix
            lead = f"{marker} {prefix}"
            lead_out = _run_dba(lead)
            assert lead_out == lead
            assert _run_dba(lead_out) == lead_out

        _check()
    finally:
        con.close()


def test_transactions_preset_memo_jw_levels_and_splink_compile() -> None:
    """Verify transactions_origin_destination memo levels include 0.92/0.85/0.75 in order with sentinel."""
    # Arrange
    presets_map: dict[str, dict[str, Any]] = presets_mod._PRESET_CONFIGS
    tx_cfg = presets_map["transactions_origin_destination"]
    memo_cmp = next(c for c in tx_cfg["comparisons"] if c["output_column_name"] == "memo")
    lvls = memo_cmp["comparison_levels"]

    # Act
    labels = [lv["label"] for lv in lvls]
    con = duckdb.connect(":memory:")
    register_sql_macros(con)
    con.execute(
        "CREATE TABLE tx_l (unique_id INT, memo VARCHAR, transaction_date DATE, amount DOUBLE);"
        "CREATE TABLE tx_r (unique_id INT, memo VARCHAR, transaction_date DATE, amount DOUBLE);"
        "INSERT INTO tx_l VALUES (1, 'acme corp payment', DATE '2026-01-01', 100.0);"
        "INSERT INTO tx_r VALUES (2, 'acme corp paymnt', DATE '2026-01-02', 100.0);"
    )
    try:
        sd = compile_settings_dict(
            {
                "link_type": "link_only",
                "comparisons": tx_cfg["comparisons"],
                "blocking_rules": ['l."amount" = r."amount"'],
            }
        )
        rows = create_splink_linker(con, ["tx_l", "tx_r"], sd).inference.predict().as_duckdbpyrelation().fetchall()
    finally:
        con.close()

    # Assert
    assert lvls[0]["is_null_level"] is True
    assert 'jaro_winkler_similarity("memo_l", "memo_r") = -100' in lvls[0]["sql_condition"]
    assert labels == [
        "Null",
        "Exact match",
        "Same payer name/initials",
        "10-char prefix match",
        "Jaro-Winkler >= 0.92",
        "Jaro-Winkler >= 0.85",
        "6-char prefix match",
        "Jaro-Winkler >= 0.75",
        "All other comparisons",
    ]
    assert 'jaro_winkler_similarity("memo_l", "memo_r") >= 0.92' in lvls[4]["sql_condition"]
    assert 'jaro_winkler_similarity("memo_l", "memo_r") >= 0.85' in lvls[5]["sql_condition"]
    assert 'jaro_winkler_similarity("memo_l", "memo_r") >= 0.75' in lvls[7]["sql_condition"]
    assert len(rows) == 1
