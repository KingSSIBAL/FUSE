"""Unit tests for PH legal-form seeds, DBA boilerplate stripping, and transactions memo preset."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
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


def _preset_cfg(name: str) -> dict[str, Any]:
    configs: dict[str, dict[str, Any]] = presets_mod._PRESET_CONFIGS
    return configs[name]


def _cmp_levels(preset: str, col: str) -> list[dict[str, Any]]:
    comparisons: list[dict[str, Any]] = _preset_cfg(preset)["comparisons"]
    cmp_dict = next(c for c in comparisons if c["output_column_name"] == col)
    levels: list[dict[str, Any]] = cmp_dict["comparison_levels"]
    return levels


def _base_null_sql(col: str) -> str:
    return (
        f'"{col}_l" IS NULL OR "{col}_r" IS NULL OR '
        f"TRIM(CAST(\"{col}_l\" AS VARCHAR)) = '' OR TRIM(CAST(\"{col}_r\" AS VARCHAR)) = ''"
    )


def _null_level(col: str, sent: str | None = None) -> dict[str, Any]:
    sql = f"{sent} OR {_base_null_sql(col)}" if sent else _base_null_sql(col)
    return {"sql_condition": sql, "label": "Null", "label_for_charts": "Null", "is_null_level": True}


def _exact_level(col: str, tf: bool = True) -> dict[str, Any]:
    return {
        "sql_condition": f'"{col}_l" = "{col}_r"',
        "label": "Exact match",
        "label_for_charts": "Exact match",
        "tf_adjustment": tf,
    }


_ELSE_LEVEL: dict[str, Any] = {
    "sql_condition": "ELSE",
    "label": "All other comparisons",
    "label_for_charts": "All other comparisons",
}


def test_bundled_datasets_exact_catalog() -> None:
    """Pin all six bundled datasets: names, descriptions, row/cluster counts, modes, ground truth."""
    # Arrange / Act
    actual = [
        (d.name, d.description, d.row_count, d.cluster_count, d.mode, d.has_ground_truth)
        for d in presets_mod._BUNDLED_DATASETS
    ]

    # Assert
    assert actual == [
        (
            "fake_1000",
            "Splink 5 synthetic person deduplication dataset (1,000 rows, 251 clusters)",
            1000,
            251,
            "dedupe",
            True,
        ),
        (
            "febrl3",
            "FEBRL3 synthetic demographic deduplication dataset (5,000 rows, 2,000 clusters)",
            5000,
            2000,
            "dedupe",
            True,
        ),
        (
            "febrl3_link_and_dedupe",
            "FEBRL3 two-source link and dedupe dataset (2.5k + 2.5k rows, 2,000 clusters)",
            5000,
            2000,
            "link_and_dedupe",
            True,
        ),
        (
            "febrl4",
            "FEBRL4 two-source record linkage dataset (5k + 5k rows, 5,000 clusters)",
            10000,
            5000,
            "link_only",
            True,
        ),
        (
            "historical_50k",
            "Historical 19th-century UK census deduplication dataset (50,578 rows, 5,156 clusters)",
            50578,
            5156,
            "dedupe",
            True,
        ),
        (
            "transactions_origin_destination",
            "Two-source financial transaction linkage dataset (45k + 45k rows, 45,326 clusters)",
            90652,
            45326,
            "link_only",
            True,
        ),
    ]


def test_preset_catalog_meta_semantics_recalls_and_truth() -> None:
    """Pin preset keys/order, link_mode, deterministic_recall floats, truth_col, semantic_types."""
    # Arrange
    expected: dict[str, tuple[str, float, dict[str, str]]] = {
        "fake_1000": (
            "dedupe",
            0.70,
            {"first_name": "person_name", "surname": "person_name", "dob": "date", "city": "city", "email": "email"},
        ),
        "febrl3": (
            "dedupe",
            0.85,
            {
                "given_name": "person_name",
                "surname": "person_name",
                "date_of_birth": "date",
                "postcode": "postal_code",
                "suburb": "city",
            },
        ),
        "febrl4": (
            "link_only",
            0.85,
            {
                "given_name": "person_name",
                "surname": "person_name",
                "date_of_birth": "date",
                "postcode": "postal_code",
                "suburb": "city",
            },
        ),
        "febrl3_link_and_dedupe": (
            "link_and_dedupe",
            0.85,
            {
                "given_name": "person_name",
                "surname": "person_name",
                "date_of_birth": "date",
                "postcode": "postal_code",
                "suburb": "city",
            },
        ),
        "transactions_origin_destination": (
            "link_only",
            0.25,
            {"memo": "free_text", "transaction_date": "date", "amount": "numeric"},
        ),
        "historical_50k": (
            "dedupe",
            0.50,
            {
                "first_name": "person_name",
                "surname": "person_name",
                "dob": "date",
                "birth_place": "city",
                "postcode_fake": "postal_code",
            },
        ),
    }

    # Act / Assert
    assert list(presets_mod._PRESET_CONFIGS) == [
        "fake_1000",
        "febrl3",
        "febrl4",
        "febrl3_link_and_dedupe",
        "transactions_origin_destination",
        "historical_50k",
    ]
    for name, (link_mode, recall, semantics) in expected.items():
        cfg = _preset_cfg(name)
        assert cfg["link_mode"] == link_mode, name
        assert cfg["deterministic_recall"] == recall, name
        assert type(cfg["deterministic_recall"]) is float, name
        assert cfg["truth_col"] == "cluster", name
        assert cfg["semantic_types"] == semantics, name


def test_preset_macros_blocking_training_and_deterministic_rules() -> None:
    """Pin macro ids, blocking ids/order, training and deterministic rules for every preset."""
    # Arrange
    febrl_training = [
        'l."given_name" = r."given_name" AND l."surname" = r."surname"',
        'l."date_of_birth" = r."date_of_birth" AND l."postcode" = r."postcode"',
        'l."soc_sec_id" = r."soc_sec_id"',
    ]
    febrl_deterministic = [
        'l."soc_sec_id" = r."soc_sec_id" AND l."date_of_birth" = r."date_of_birth"',
        'l."given_name" = r."given_name" AND l."surname" = r."surname" AND l."date_of_birth" = r."date_of_birth"',
    ]
    febrl_blocking_ids = [
        "br_soc_sec_id",
        "br_given_surname",
        "br_dob_postcode",
        "br_surname_dob",
        "br_given_dob",
        "br_addr_suburb",
        "br_postcode_street",
    ]
    febrl_macros = [
        "macro_given_name",
        "macro_surname",
        "macro_street_number",
        "macro_address_1",
        "macro_suburb",
        "macro_state",
        "macro_date_of_birth",
    ]
    expected: dict[str, dict[str, Any]] = {
        "fake_1000": {
            "macros": ["macro_first_name", "macro_surname", "macro_city", "macro_email"],
            "blocking": [
                "br_first_name",
                "br_surname",
                "br_dob",
                "br_email",
                "br_name_swap_lr",
                "br_email_prefix",
                "br_dob_year",
                "br_dob_month_day",
            ],
            "training": [
                'l."first_name" = r."first_name" AND l."dob" = r."dob"',
                'l."surname" = r."surname" AND l."city" = r."city"',
                'l."email" = r."email"',
            ],
            "deterministic": [
                'l."first_name" = r."first_name" AND l."surname" = r."surname" AND l."dob" = r."dob"',
                'l."email" = r."email"',
            ],
            "comparisons": ["first_name", "surname", "dob", "city", "email"],
        },
        "febrl3": {
            "macros": febrl_macros,
            "blocking": febrl_blocking_ids,
            "training": febrl_training,
            "deterministic": febrl_deterministic,
            "comparisons": [
                "given_name",
                "surname",
                "date_of_birth",
                "soc_sec_id",
                "postcode",
                "address_1",
                "suburb",
                "street_number",
            ],
        },
        "febrl4": {
            "macros": febrl_macros,
            "blocking": febrl_blocking_ids,
            "training": febrl_training,
            "deterministic": febrl_deterministic,
            "comparisons": [
                "given_name",
                "surname",
                "date_of_birth",
                "soc_sec_id",
                "postcode",
                "address_1",
                "suburb",
                "street_number",
            ],
        },
        "febrl3_link_and_dedupe": {
            "macros": febrl_macros,
            "blocking": febrl_blocking_ids,
            "training": febrl_training,
            "deterministic": febrl_deterministic,
            "comparisons": [
                "given_name",
                "surname",
                "date_of_birth",
                "soc_sec_id",
                "postcode",
                "address_1",
                "suburb",
                "street_number",
            ],
        },
        "transactions_origin_destination": {
            "macros": ["macro_memo"],
            "blocking": [
                "br_amount_exact",
                "br_memo_exact",
                "br_memo6_month",
                "br_memo4_week",
                "br_memo4_plus1d",
                "br_memo4_plus2d",
            ],
            "training": [
                'l."amount" = r."amount"',
                'substr(l."memo", 1, 8) = substr(r."memo", 1, 8) AND date_trunc(\'week\', l."transaction_date") = date_trunc(\'week\', r."transaction_date")',
            ],
            "deterministic": ['l."amount" = r."amount" AND substr(l."memo", 1, 6) = substr(r."memo", 1, 6)'],
            "comparisons": ["memo", "transaction_date", "amount"],
        },
        "historical_50k": {
            "macros": [
                "macro_first_name",
                "macro_surname",
                "macro_birth_place",
                "macro_postcode_fake",
                "macro_occupation",
                "macro_gender",
            ],
            "blocking": [
                "br_first_surname",
                "br_outward_pc_year",
                "br_birthplace_year",
                "br_surname_year",
                "br_firstname_year",
                "br_postcode_exact",
                "br_surname_birthplace",
                "br_firstname_birthplace",
                "br_surname_month_day",
                "br_surname_inward_pc",
                "br_dob_occupation",
                "br_prefix3_year",
                "br_prefix3_birthplace",
            ],
            "training": [
                'l."first_name" = r."first_name" AND l."surname" = r."surname" AND substr(l."dob", 1, 4) = substr(r."dob", 1, 4)',
                'l."postcode_fake" = r."postcode_fake" AND l."birth_place" = r."birth_place"',
            ],
            "deterministic": [
                'l."first_name" = r."first_name" AND l."surname" = r."surname" AND l."dob" = r."dob"',
                'l."postcode_fake" = r."postcode_fake" AND l."surname" = r."surname"',
            ],
            "comparisons": ["first_name", "surname", "dob", "birth_place", "postcode_fake", "occupation", "gender"],
        },
    }

    # Act / Assert
    for name, want in expected.items():
        cfg = _preset_cfg(name)
        assert [m["id"] for m in cfg["macros"]] == want["macros"], name
        assert [b["id"] for b in cfg["blocking"]] == want["blocking"], name
        assert cfg["training_rules"] == want["training"], name
        assert cfg["deterministic_matching_rules"] == want["deterministic"], name
        assert [c["output_column_name"] for c in cfg["comparisons"]] == want["comparisons"], name


@pytest.mark.parametrize(
    ("preset", "col"),
    [("fake_1000", "first_name"), ("transactions_origin_destination", "memo"), ("historical_50k", "occupation")],
)
def test_clean_text_macro_exact_shape(preset: str, col: str) -> None:
    """Pin _clean_text_macro output: macro_<col> id, Clean name, trim/lowercase/null_if steps."""
    # Arrange / Act
    macros: list[dict[str, Any]] = _preset_cfg(preset)["macros"]
    macro = next(m for m in macros if m["input_column"] == col)

    # Assert
    assert macro == {
        "id": f"macro_{col}",
        "name": f"Clean {col}",
        "input_column": col,
        "output_column": col,
        "steps": [
            {"type": "trim", "params": {}},
            {"type": "lowercase", "params": {}},
            {"type": "null_if", "params": {"values": [""]}},
        ],
    }


def test_blocking_exact_entries_fake_and_tail_entries() -> None:
    """Pin exact blocking dicts (id/rule_sql/description) for fake_1000 and complex tail rules."""
    # Arrange / Act / Assert
    assert _preset_cfg("fake_1000")["blocking"] == [
        {
            "id": "br_first_name",
            "rule_sql": 'l."first_name" = r."first_name"',
            "description": "Exact match on first_name",
        },
        {"id": "br_surname", "rule_sql": 'l."surname" = r."surname"', "description": "Exact match on surname"},
        {"id": "br_dob", "rule_sql": 'l."dob" = r."dob"', "description": "Exact match on dob"},
        {"id": "br_email", "rule_sql": 'l."email" = r."email"', "description": "Exact match on email"},
        {
            "id": "br_name_swap_lr",
            "rule_sql": 'l."first_name" = r."surname"',
            "description": "Swapped first_name and surname",
        },
        {
            "id": "br_email_prefix",
            "rule_sql": 'substr(l."email", 1, 3) = substr(r."email", 1, 3)',
            "description": "Email 3-char prefix match",
        },
        {
            "id": "br_dob_year",
            "rule_sql": 'substr(CAST(l."dob" AS VARCHAR), 1, 4) = substr(CAST(r."dob" AS VARCHAR), 1, 4)',
            "description": "Exact match on birth year",
        },
        {
            "id": "br_dob_month_day",
            "rule_sql": 'substr(CAST(l."dob" AS VARCHAR), 6, 5) = substr(CAST(r."dob" AS VARCHAR), 6, 5)',
            "description": "Exact match on birth month and day",
        },
    ]
    tx_blocking: list[dict[str, Any]] = _preset_cfg("transactions_origin_destination")["blocking"]
    assert tx_blocking[-2:] == [
        {
            "id": "br_memo4_plus1d",
            "rule_sql": 'substr(l."memo", 1, 4) = substr(r."memo", 1, 4) AND (r."transaction_date" + INTERVAL 1 DAY) = l."transaction_date"',
            "description": "Memo 4-char prefix and +1 day offset",
        },
        {
            "id": "br_memo4_plus2d",
            "rule_sql": 'substr(l."memo", 1, 4) = substr(r."memo", 1, 4) AND (r."transaction_date" + INTERVAL 2 DAY) = l."transaction_date"',
            "description": "Memo 4-char prefix and +2 day offset",
        },
    ]
    hist_blocking: list[dict[str, Any]] = _preset_cfg("historical_50k")["blocking"]
    assert hist_blocking[-1] == {
        "id": "br_prefix3_birthplace",
        "rule_sql": 'substr(l."first_name", 1, 3) = substr(r."first_name", 1, 3) AND substr(l."surname", 1, 3) = substr(r."surname", 1, 3) AND l."birth_place" = r."birth_place"',
        "description": "3-char name prefixes and birth_place match",
    }


def test_jw_comparison_exact_levels_surname() -> None:
    """Pin JW branch: -100 sentinel null, exact tf=True, >=0.92/>=0.80 formatted levels, ELSE."""
    # Arrange / Act
    jw = 'jaro_winkler_similarity("surname_l", "surname_r")'

    # Assert
    assert _cmp_levels("fake_1000", "surname") == [
        _null_level("surname", f"{jw} = -100"),
        _exact_level("surname"),
        {"sql_condition": f"{jw} >= 0.92", "label": "Jaro-Winkler >= 0.92", "label_for_charts": "Jaro-Winkler >= 0.92"},
        {"sql_condition": f"{jw} >= 0.80", "label": "Jaro-Winkler >= 0.80", "label_for_charts": "Jaro-Winkler >= 0.80"},
        _ELSE_LEVEL,
    ]


@pytest.mark.parametrize(
    ("preset", "col", "thresholds"),
    [
        ("fake_1000", "city", ["0.85"]),
        ("fake_1000", "email", ["0.92", "0.80"]),
        ("febrl3", "given_name", ["0.92", "0.80"]),
        ("febrl3", "address_1", ["0.88"]),
        ("febrl3", "suburb", ["0.88"]),
        ("historical_50k", "first_name", ["0.90", "0.80"]),
        ("historical_50k", "surname", ["0.90", "0.80"]),
        ("historical_50k", "birth_place", ["0.88"]),
    ],
)
def test_jw_threshold_levels_across_presets(preset: str, col: str, thresholds: list[str]) -> None:
    """Pin JW >= threshold SQL/label pairs (2-decimal formatting) for every JW comparison."""
    # Arrange / Act
    levels = _cmp_levels(preset, col)
    jw = f'jaro_winkler_similarity("{col}_l", "{col}_r")'

    # Assert
    assert levels[0] == _null_level(col, f"{jw} = -100")
    assert [(lv["sql_condition"], lv["label"]) for lv in levels[2:-1]] == [
        (f"{jw} >= {t}", f"Jaro-Winkler >= {t}") for t in thresholds
    ]
    assert levels[-1] == _ELSE_LEVEL


def test_dl_levels_sentinel_only_when_more_than_one_threshold() -> None:
    """Pin DL branch: len(dl)>1 adds -100 sentinel (date_of_birth), len==1 has none (postcode)."""
    # Arrange
    dl_dob = 'damerau_levenshtein(CAST("date_of_birth_l" AS VARCHAR), CAST("date_of_birth_r" AS VARCHAR))'
    dl_pc = 'damerau_levenshtein(CAST("postcode_l" AS VARCHAR), CAST("postcode_r" AS VARCHAR))'

    # Assert
    assert _cmp_levels("febrl3", "date_of_birth") == [
        _null_level("date_of_birth", f"{dl_dob} = -100"),
        _exact_level("date_of_birth"),
        {
            "sql_condition": f"{dl_dob} <= 1",
            "label": "Damerau-Levenshtein <= 1",
            "label_for_charts": "Damerau-Levenshtein <= 1",
        },
        {
            "sql_condition": f"{dl_dob} <= 2",
            "label": "Damerau-Levenshtein <= 2",
            "label_for_charts": "Damerau-Levenshtein <= 2",
        },
        _ELSE_LEVEL,
    ]
    assert _cmp_levels("febrl3", "postcode") == [
        _null_level("postcode"),
        _exact_level("postcode"),
        {
            "sql_condition": f"{dl_pc} <= 1",
            "label": "Damerau-Levenshtein <= 1",
            "label_for_charts": "Damerau-Levenshtein <= 1",
        },
        _ELSE_LEVEL,
    ]
    assert "-100" not in str(_cmp_levels("febrl3", "postcode")[0]["sql_condition"])


def test_dl_synthetic_empty_and_three_thresholds() -> None:
    """Distinguish len(dl)>1 from ==/!=/>=/<=/</> mutants: dl=[] no sentinel, dl=[1,2,3] sentinel + <=3."""
    # Arrange / Act
    compile_cmp = presets_mod._compile_cmp
    empty = compile_cmp({"col": "x", "dl": []})
    three = compile_cmp({"col": "x", "dl": [1, 2, 3]})
    dl_x = 'damerau_levenshtein(CAST("x_l" AS VARCHAR), CAST("x_r" AS VARCHAR))'

    # Assert
    assert empty["comparison_levels"] == [_null_level("x"), _exact_level("x"), _ELSE_LEVEL]
    assert three["comparison_levels"][0] == _null_level("x", f"{dl_x} = -100")
    assert three["comparison_levels"][2] == {
        "sql_condition": f"{dl_x} <= 1",
        "label": "Damerau-Levenshtein <= 1",
        "label_for_charts": "Damerau-Levenshtein <= 1",
    }
    assert three["comparison_levels"][-2] == {
        "sql_condition": f"{dl_x} <= 3",
        "label": "Damerau-Levenshtein <= 3",
        "label_for_charts": "Damerau-Levenshtein <= 3",
    }


def test_explicit_levels_with_sentinel_and_jw_sentinel() -> None:
    """Pin explicit-levels branches: sentinel strings, jw_sentinel=True, and no-sentinel base null."""
    # Arrange
    dl_dob = 'damerau_levenshtein(CAST("dob_l" AS VARCHAR), CAST("dob_r" AS VARCHAR))'
    jw_first = 'jaro_winkler_similarity("first_name_l", "first_name_r")'

    # Assert
    fake_dob = _cmp_levels("fake_1000", "dob")
    assert fake_dob[0] == _null_level("dob", f"{dl_dob} = -100")
    assert [(lv["sql_condition"], lv["label"]) for lv in fake_dob[2:-1]] == [
        (f"{dl_dob} <= 1", "Damerau-Levenshtein <= 1"),
        (f"{dl_dob} <= 2", "Damerau-Levenshtein <= 2"),
        ('abs(date_diff(\'day\', TRY_CAST("dob_l" AS DATE), TRY_CAST("dob_r" AS DATE))) <= 365', "Within 1 year"),
    ]
    fake_first = _cmp_levels("fake_1000", "first_name")
    assert fake_first[0] == _null_level("first_name", f"{jw_first} = -100")
    assert fake_first[2] == {
        "sql_condition": '"first_name_l" = "surname_r" AND "surname_l" = "first_name_r"',
        "label": "Columns reversed",
        "label_for_charts": "Columns reversed",
    }
    assert _cmp_levels("historical_50k", "dob")[0] == _null_level("dob")
    assert _cmp_levels("historical_50k", "postcode_fake")[0] == _null_level("postcode_fake")
    amount = _cmp_levels("transactions_origin_destination", "amount")
    assert amount[0] == _null_level("amount")
    assert [lv["label"] for lv in amount] == [
        "Null",
        "Exact match",
        "Within 2%",
        "Within 5%",
        "Within 12%",
        "All other comparisons",
    ]
    assert amount[-2]["sql_condition"].endswith("<= 0.12")


def test_memo_explicit_levels_exact_sql() -> None:
    """Pin transactions memo explicit levels exactly, including prefix lengths and JW thresholds."""
    # Arrange / Act
    levels = _cmp_levels("transactions_origin_destination", "memo")

    # Assert
    assert [(lv["sql_condition"], lv["label"]) for lv in levels] == [
        (_null_level("memo", 'jaro_winkler_similarity("memo_l", "memo_r") = -100')["sql_condition"], "Null"),
        ('"memo_l" = "memo_r"', "Exact match"),
        (
            "regexp_extract(\"memo_l\", '^[a-z]+\\s+[a-z]+', 0) = regexp_extract(\"memo_r\", '^[a-z]+\\s+[a-z]+', 0) AND length(regexp_extract(\"memo_l\", '^[a-z]+\\s+[a-z]+', 0)) >= 3",
            "Same payer name/initials",
        ),
        ('substr("memo_l", 1, 10) = substr("memo_r", 1, 10)', "10-char prefix match"),
        ('jaro_winkler_similarity("memo_l", "memo_r") >= 0.92', "Jaro-Winkler >= 0.92"),
        ('jaro_winkler_similarity("memo_l", "memo_r") >= 0.85', "Jaro-Winkler >= 0.85"),
        ('substr("memo_l", 1, 6) = substr("memo_r", 1, 6)', "6-char prefix match"),
        ('jaro_winkler_similarity("memo_l", "memo_r") >= 0.75', "Jaro-Winkler >= 0.75"),
        ("ELSE", "All other comparisons"),
    ]


def test_custom_levels_transaction_date_and_synthetic_flags() -> None:
    """Pin custom_levels: len>2-and-truthy third element sets is_null_level; False/absent does not."""
    # Arrange / Act / Assert
    assert _cmp_levels("transactions_origin_destination", "transaction_date") == [
        {
            "sql_condition": '"transaction_date_l" IS NULL OR "transaction_date_r" IS NULL',
            "label": "Null",
            "label_for_charts": "Null",
            "is_null_level": True,
        },
        {
            "sql_condition": '"transaction_date_l" = "transaction_date_r"',
            "label": "Same day",
            "label_for_charts": "Same day",
        },
        {
            "sql_condition": 'abs(date_diff(\'day\', TRY_CAST("transaction_date_l" AS DATE), TRY_CAST("transaction_date_r" AS DATE))) BETWEEN 1 AND 2',
            "label": "1 to 2 days after origin",
            "label_for_charts": "1 to 2 days after origin",
        },
        {
            "sql_condition": 'abs(date_diff(\'day\', TRY_CAST("transaction_date_l" AS DATE), TRY_CAST("transaction_date_r" AS DATE))) BETWEEN 3 AND 5',
            "label": "3 to 5 days after origin",
            "label_for_charts": "3 to 5 days after origin",
        },
        {
            "sql_condition": 'abs(date_diff(\'day\', TRY_CAST("transaction_date_l" AS DATE), TRY_CAST("transaction_date_r" AS DATE))) BETWEEN 6 AND 14',
            "label": "6 to 14 days after origin",
            "label_for_charts": "6 to 14 days after origin",
        },
        _ELSE_LEVEL,
    ]
    synthetic = presets_mod._compile_cmp(
        {"col": "x", "custom_levels": [["a_sql", "A", True], ["b_sql", "B", False], ["c_sql", "C"]]}
    )
    assert synthetic == {
        "output_column_name": "x",
        "comparison_description": "Comparison for x",
        "comparison_levels": [
            {"sql_condition": "a_sql", "label": "A", "label_for_charts": "A", "is_null_level": True},
            {"sql_condition": "b_sql", "label": "B", "label_for_charts": "B"},
            {"sql_condition": "c_sql", "label": "C", "label_for_charts": "C"},
        ],
    }


def test_tf_adjustment_false_and_bare_string_occupation() -> None:
    """Pin tf=False (street_number, gender) vs default tf=True, and bare-string occupation levels."""
    # Arrange / Act / Assert
    assert _cmp_levels("febrl3", "street_number") == [
        _null_level("street_number"),
        _exact_level("street_number", tf=False),
        _ELSE_LEVEL,
    ]
    assert _cmp_levels("febrl4", "street_number")[1]["tf_adjustment"] is False
    assert _cmp_levels("historical_50k", "gender") == [
        _null_level("gender"),
        _exact_level("gender", tf=False),
        _ELSE_LEVEL,
    ]
    assert _cmp_levels("historical_50k", "occupation") == [
        _null_level("occupation"),
        _exact_level("occupation"),
        _ELSE_LEVEL,
    ]
    assert _cmp_levels("historical_50k", "occupation")[1]["tf_adjustment"] is True


def test_febrl_family_equality_and_copy_isolation() -> None:
    """febrl4/link_and_dedupe equal febrl3 except link_mode; semantic/rules copies are independent."""
    # Arrange
    febrl3 = _preset_cfg("febrl3")
    febrl4 = _preset_cfg("febrl4")
    linked = _preset_cfg("febrl3_link_and_dedupe")

    # Assert
    assert febrl4["comparisons"] == febrl3["comparisons"]
    assert linked["comparisons"] == febrl3["comparisons"]
    assert febrl4["blocking"] == febrl3["blocking"]
    assert febrl4["link_mode"] != febrl3["link_mode"]
    assert linked["link_mode"] == "link_and_dedupe"
    assert febrl4["semantic_types"] is not febrl3["semantic_types"]
    assert febrl4["training_rules"] is not febrl3["training_rules"]
    assert febrl4["deterministic_matching_rules"] is not febrl3["deterministic_matching_rules"]
    assert febrl4["macros"] is not febrl3["macros"]
    assert febrl4["blocking"] is not febrl3["blocking"]

    # Act: mutate febrl4 copies, then restore
    original_name: str = febrl4["semantic_types"]["given_name"]
    febrl4["semantic_types"]["given_name"] = "MUTATED"
    febrl4["training_rules"].append("MUTATED")
    try:
        # Assert
        assert febrl3["semantic_types"]["given_name"] == original_name
        assert "MUTATED" not in febrl3["training_rules"]
    finally:
        febrl4["semantic_types"]["given_name"] = original_name
        febrl4["training_rules"].pop()


def test_all_comparisons_descriptions_else_and_label_for_charts() -> None:
    """Every comparison: 'Comparison for <col>', ELSE tail, label_for_charts == label, first null flag."""
    # Arrange / Act / Assert
    for cfg_name, cfg in presets_mod._PRESET_CONFIGS.items():
        comparisons: list[dict[str, Any]] = cfg["comparisons"]
        for cmp_dict in comparisons:
            col: str = cmp_dict["output_column_name"]
            levels: list[dict[str, Any]] = cmp_dict["comparison_levels"]
            assert cmp_dict["comparison_description"] == f"Comparison for {col}", (cfg_name, col)
            assert levels[-1] == _ELSE_LEVEL or cmp_dict["output_column_name"] == "transaction_date", (cfg_name, col)
            assert all(lv["label_for_charts"] == lv["label"] for lv in levels), (cfg_name, col)
            assert levels[0]["is_null_level"] is True, (cfg_name, col)


def test_compile_cmp_runtime_dl_levels_sentinels_and_reload() -> None:
    """Exercise _compile_cmp directly at runtime for dl len 1 vs 2, explicit levels/sentinels, and module reload."""
    compile_cmp = presets_mod._compile_cmp
    dl_one = compile_cmp({"col": "pc", "dl": [1]})["comparison_levels"]
    dl_two = compile_cmp({"col": "dob", "dl": [1, 2]})["comparison_levels"]
    assert dl_one[0] == _null_level("pc")
    assert dl_two[0] == _null_level(
        "dob", 'damerau_levenshtein(CAST("dob_l" AS VARCHAR), CAST("dob_r" AS VARCHAR)) = -100'
    )

    jw_lvls = compile_cmp({"col": "nm", "jw_sentinel": True, "levels": [["cond_a", "Label A"]]})["comparison_levels"]
    assert jw_lvls[0] == _null_level("nm", 'jaro_winkler_similarity("nm_l", "nm_r") = -100')
    assert (jw_lvls[2]["sql_condition"], jw_lvls[2]["label"]) == ("cond_a", "Label A")

    cust_lvls = compile_cmp({"col": "dt", "sentinel": "CUSTOM = -100", "levels": [["cond_b", "Label B"]]})[
        "comparison_levels"
    ]
    assert cust_lvls[0] == _null_level("dt", "CUSTOM = -100")
    assert (cust_lvls[2]["sql_condition"], cust_lvls[2]["label"]) == ("cond_b", "Label B")

    assert presets_mod.__file__ is not None
    spec = importlib.util.spec_from_file_location("_fuse_presets_isolated_check", presets_mod.__file__)
    assert spec is not None
    assert spec.loader is not None
    isolated = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(isolated)
    assert isolated._PRESET_CONFIGS["fake_1000"]["blocking"][0]["description"] == "Exact match on first_name"
