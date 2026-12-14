"""Unit and Splink 5 integration tests for S2_br 128-bit org SimHash signature and branch-number conflict gate."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pytest
import sqlglot
from sqlglot import exp

from fused_engine.comparisons import list_builtin_templates
from fused_engine.normalize.compiler import NON_SPILLABLE_FUNCS
from fused_engine.normalize.org_signature import (
    DEFAULT_ORG_HAMMING_THRESHOLDS,
    ORG_SIMHASH_ALIASES,
    ORG_SIMHASH_STEP,
    ORG_SIMHASH_SUFFIX,
    branch_conflict_predicate_sql,
    branch_number_extract_sql,
    build_org_simhash_branch_comparison,
    compile_org_simhash_sql,
    extract_org_feature_weights,
    extract_org_features,
    is_org_simhash_macro,
    plan_org_simhash_sql,
    preview_org_simhash,
    simhash_128_from_features,
    simhash_128_from_text,
    simhash_128_hamming,
    simhash_128_pyarrow_array,
    simhash_agreement_sql,
    simhash_hamming_sql,
    validate_org_simhash_macro,
    validate_org_simhash_params,
)
from fused_engine.schemas import MacroDefinition, MacroStep
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.settings import compile_settings_dict
from fused_engine.sqlutil import sql_str
from tests.conftest import capped_examples

if TYPE_CHECKING:
    from pathlib import Path

    import duckdb


def test_org_simhash_edge_cases_and_exact_contracts(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify parameter/macro boundaries, sequence/zero-weight features, SQL custom cols, and branch regex boundaries."""
    # _norm_step whitespace/case + disabled step handling
    assert is_org_simhash_macro(
        MacroDefinition(id="m1", name="M1", input_column="a", output_column="b", steps=[MacroStep(type=" S2_BR ")])
    )
    assert not is_org_simhash_macro(
        MacroDefinition(
            id="m2",
            name="M2",
            input_column="a",
            output_column="b",
            steps=[MacroStep(type="org_simhash_128", enabled=False)],
        )
    )
    assert not is_org_simhash_macro(
        MacroDefinition(id="m3", name="M3", input_column="a", output_column="b", steps=[MacroStep(type="lower")])
    )

    # Seed boundary validation (None, 0, 2^63-1 valid; 2^63, str, False invalid)
    assert validate_org_simhash_params(None) == 42
    assert validate_org_simhash_params({}) == 42
    assert validate_org_simhash_params({"seed": None}) == 42
    assert validate_org_simhash_params({"seed": 0}) == 0
    max_seed = (1 << 63) - 1
    assert validate_org_simhash_params({"seed": max_seed}) == max_seed
    for bad_seed in (1 << 63, -1, False, "42"):
        with pytest.raises(ValueError, match=r"(?:integer|out of range)"):
            validate_org_simhash_params({"seed": bad_seed})

    # Disabled step after org_simhash_128 is allowed; whitespace/case in-place raises Signature step error
    assert (
        validate_org_simhash_macro(
            MacroDefinition(
                id="m_dis",
                name="Dis",
                input_column="a",
                output_column="b",
                steps=[MacroStep(type="simhash_128", params={"seed": 7}), MacroStep(type="lower", enabled=False)],
            )
        )
        == 7
    )
    with pytest.raises(ValueError, match=r"Signature step.*_s2br"):
        validate_org_simhash_macro(
            MacroDefinition(
                id="m_ip",
                name="IP",
                input_column="Company_Name ",
                output_column=" company_name",
                steps=[MacroStep(type="trim"), MacroStep(type="org_simhash_128")],
            )
        )

    # Feature extraction word-length boundaries (1, 2, 3) and Sequence vs Mapping with 0.0 weight
    assert extract_org_features("a") == ("w:a",)
    assert extract_org_features("ab") == ("w:ab",)
    assert extract_org_features("abc") == ("g:abc", "w:abc")
    assert extract_org_features("---") == ()
    assert simhash_128_from_features(["w:a", "w:a", "w:b"], seed=7) == simhash_128_from_features(["w:a", "w:b"], seed=7)
    assert simhash_128_from_features({"w:a": 1.0, "w:b": 0.0}, seed=7) == simhash_128_from_features(
        {"w:a": 1.0}, seed=7
    )
    with pytest.raises(ValueError, match="bool"):
        simhash_128_from_features({"w:a": False})

    # Custom SQL columns, seed=99 parity, and exact 37-char preview hex format
    ephemeral_duckdb_con.execute(
        "CREATE TABLE custom_s2 (org_raw VARCHAR); INSERT INTO custom_s2 VALUES ('a'), ('ab'), ('abc'), ('---'), (NULL);"
    )
    csql = compile_org_simhash_sql(
        'SELECT DISTINCT "org_raw" FROM "custom_s2"', seed=99, raw_col="org_raw", out_col="org_sig"
    )
    crows = dict(ephemeral_duckdb_con.execute(csql).fetchall())
    for txt in ("a", "ab", "abc", "---", None):
        py_s = simhash_128_from_text(txt, seed=99)
        got_s = None if crows[txt] is None else (int(crows[txt]["lo"]), int(crows[txt]["hi"]))
        assert got_s == py_s
    prev = preview_org_simhash(ephemeral_duckdb_con, ["AYALA LAND", "AYALA LAND", None], params={"seed": 99})
    exp_sig = simhash_128_from_text("AYALA LAND", seed=99)
    assert exp_sig is not None
    assert prev.output_values[0] == prev.output_values[1] == f"s2br:{exp_sig[1]:016x}{exp_sig[0]:016x}"
    assert prev.output_values[2] is None
    assert ephemeral_duckdb_con.execute("SELECT 1").fetchone() == (1,)
    assert (
        validate_org_simhash_macro(
            MacroDefinition(
                id="m_lex", name="Lex", input_column="z_org", output_column="a_s2br", steps=[MacroStep(type="s2_br")]
            )
        )
        == 42
    )


def test_org_simhash_branch_regex_and_comparison_thresholds(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify identifier validation labels, null Hamming, branch regex boundaries, and threshold/prior contracts."""
    with pytest.raises(ValueError, match="signature column"):
        simhash_hamming_sql("bad;col")
    with pytest.raises(ValueError, match="name column"):
        branch_conflict_predicate_sql(" ")
    with pytest.raises(ValueError, match="signature column"):
        build_org_simhash_branch_comparison("company_name", sig_col="bad;col")
    assert ephemeral_duckdb_con.execute(
        f"SELECT ({simhash_hamming_sql(' sig ')}) FROM (SELECT NULL::STRUCT(lo UBIGINT, hi UBIGINT) AS sig_l, NULL::STRUCT(lo UBIGINT, hi UBIGINT) AS sig_r)"
    ).fetchone() == (None,)
    for raw_b, exp_b in (
        ("ACME BR-NO. 007", "7"),
        ("ACME BR.NO.05", "5"),
        ("ACME CORP NO. 00", "0"),
        ("ACME # 09", "9"),
        ("ACME UNIT-04", "4"),
        ("ACME SITE/02", "2"),
        ("ACME PLANT.03", "3"),
        ("ACME DEPOT#08", "8"),
        ("ACME BRANCH 1A", ""),
        ("MYBRANCH 1", ""),
        ("ACME 01 BRANCH", ""),
    ):
        assert ephemeral_duckdb_con.execute(f"SELECT {branch_number_extract_sql('?')}", [raw_b]).fetchone() == (exp_b,)

    # Comparison thresholds boundaries, deduplication, explicit sig_col, and 3-tier priors
    t_bounds = build_org_simhash_branch_comparison(
        " company_name ", sig_col=" custom_sig ", hamming_thresholds=(1, 127)
    )
    assert t_bounds.output_column_name == "company_name"
    assert '"custom_sig_l"' in t_bounds.comparison_levels[0].sql_condition
    assert any("<= 1" in lv.sql_condition for lv in t_bounds.comparison_levels)
    assert any("<= 127" in lv.sql_condition for lv in t_bounds.comparison_levels)
    t_dedup = build_org_simhash_branch_comparison("company_name", hamming_thresholds=(30, 10, 30))
    assert [lv.label for lv in t_dedup.comparison_levels[2:4]] == ["S2_br Hamming <= 10", "S2_br Hamming <= 30"]
    t_four = build_org_simhash_branch_comparison("company_name", hamming_thresholds=(10, 20, 30, 40))
    assert len(t_four.comparison_levels) == 8
    assert t_four.comparison_levels[1].m_probability is None
    for bad_t in ((128,), (True,)):
        with pytest.raises(ValueError, match="Hamming threshold"):
            build_org_simhash_branch_comparison("company_name", hamming_thresholds=bad_t)
    default_cmp = build_org_simhash_branch_comparison("company_name")
    assert [(lv.m_probability, lv.u_probability) for lv in default_cmp.comparison_levels[1:]] == [
        (0.55, 0.001),
        (0.25, 0.005),
        (0.12, 0.02),
        (0.05, 0.03),
        (0.005, 0.05),
        (0.025, 0.894),
    ]


def test_simhash_sql_vs_python_bit_for_bit_parity_and_spillable_ast(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify DuckDB SQL produces bit-for-bit identical (lo, hi) UBIGINT pairs to Python and uses zero non-spillable ops."""
    inputs: list[str | None] = [
        "AYALA LAND COMMERCIAL HOLDINGS",
        "COMMERCIAL HOLDINGS AYALA LAND",
        "AYALA LAND COMERCIAL HOLDINGS",
        "SAN MIGUEL FOOD AND BEVERAGE INC.",
        "ACME CORP BRANCH 01",
        "ACME CORP BRANCH 2",
        "SM",
        "A B",
        "123-456 TRADING CO.",
        "---",
        "",
        None,
    ]
    tbl = pa.table({"raw_name": pa.array(inputs, type=pa.string())})
    ephemeral_duckdb_con.register("src_orgs", tbl)

    sql = compile_org_simhash_sql('SELECT DISTINCT "raw_name" AS "__raw_val" FROM "src_orgs"', seed=42)
    parsed = sqlglot.parse_one(sql, read="duckdb")
    fn_names = [(f.name if isinstance(f, exp.Anonymous) else f.sql_name()).lower() for f in parsed.find_all(exp.Func)]
    assert not [fn for fn in fn_names if any(bad in fn for bad in NON_SPILLABLE_FUNCS)]

    rows = ephemeral_duckdb_con.execute(sql).fetchall()
    sql_map = {raw: (None if sig is None else (int(sig["lo"]), int(sig["hi"]))) for raw, sig in rows}
    pa_arr = simhash_128_pyarrow_array(inputs, seed=42)
    assert pa_arr.type == pa.struct([("lo", pa.uint64()), ("hi", pa.uint64())])

    for idx, val in enumerate(inputs):
        py_sig = simhash_128_from_text(val, seed=42)
        assert sql_map[val] == py_sig
        pa_val = pa_arr[idx].as_py()
        assert (None if pa_val is None else (int(pa_val["lo"]), int(pa_val["hi"]))) == py_sig


def test_simhash_charikar_random_hyperplane_angle_law() -> None:
    """Verify empirical 1-bit agreement (128 - hamming) / 128 tracks Charikar's 1 - arccos(c) / pi across cosines."""
    for shared_count in (0, 5, 10, 15, 18, 20):
        cosine = shared_count / 20.0
        expected = 1.0 - math.acos(cosine) / math.pi
        agreements: list[float] = []
        for trial in range(40):
            shared = [f"sh_{trial}_{i}" for i in range(shared_count)]
            vec_u = dict.fromkeys([*shared, *(f"u_{trial}_{i}" for i in range(20 - shared_count))], 1.0)
            vec_v = dict.fromkeys([*shared, *(f"v_{trial}_{i}" for i in range(20 - shared_count))], 1.0)
            sig_u = simhash_128_from_features(vec_u, seed=42)
            sig_v = simhash_128_from_features(vec_v, seed=42)
            agreements.append((128 - simhash_128_hamming(sig_u, sig_v)) / 128.0)
        mean_agreement = sum(agreements) / len(agreements)
        assert abs(mean_agreement - expected) < 0.035


def test_parquet_struct_round_trip_and_hamming_sql(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify STRUCT(lo UBIGINT, hi UBIGINT) survives Parquet round-trip and scores cleanly via simhash_hamming_sql."""
    names = ["AYALA LAND COMMERCIAL HOLDINGS", "COMMERCIAL HOLDINGS AYALA LAND", "MANILA ELECTRIC COMPANY"]
    ephemeral_duckdb_con.register("raw_pq", pa.table({"id": [1, 2, 3], "name": names}))
    sig_sql = compile_org_simhash_sql('SELECT DISTINCT "name" AS "__raw_val" FROM "raw_pq"', seed=42)
    pq_path = tmp_path / "orgs_s2br.parquet"
    ephemeral_duckdb_con.execute(
        f'COPY (SELECT r.id, r.name, s."__norm_val" AS name_s2br FROM "raw_pq" r '
        f'LEFT JOIN ({sig_sql}) s ON r.name IS NOT DISTINCT FROM s."__raw_val") '
        f"TO {sql_str(pq_path.as_posix())} (FORMAT PARQUET, COMPRESSION ZSTD)"
    )

    desc = {
        str(row[0]): str(row[1])
        for row in ephemeral_duckdb_con.execute(
            f"DESCRIBE SELECT * FROM read_parquet({sql_str(pq_path.as_posix())})"
        ).fetchall()
    }
    assert desc["name_s2br"].upper() == "STRUCT(LO UBIGINT, HI UBIGINT)"

    ham_sql = simhash_hamming_sql("name_s2br")
    agr_sql = simhash_agreement_sql("name_s2br")
    pair_rows = ephemeral_duckdb_con.execute(
        f"SELECT l.id, r.id, ({ham_sql}) AS ham, ({agr_sql}) AS agr "
        f"FROM read_parquet({sql_str(pq_path.as_posix())}) AS l_src "
        f"JOIN read_parquet({sql_str(pq_path.as_posix())}) AS r_src ON l_src.id < r_src.id "
        f"CROSS JOIN LATERAL (SELECT l_src.id AS id, l_src.name_s2br AS name_s2br_l) l "
        f"CROSS JOIN LATERAL (SELECT r_src.id AS id, r_src.name_s2br AS name_s2br_r) r "
        f"ORDER BY l.id, r.id"
    ).fetchall()
    by_pair = {(int(a), int(b)): (int(h), float(ag)) for a, b, h, ag in pair_rows}
    assert by_pair[(1, 2)] == (0, 1.0)
    assert by_pair[(1, 3)][0] > 38
    assert by_pair[(1, 3)][1] < 0.72


@pytest.mark.parametrize(
    ("raw_name", "expected_branch"),
    [
        ("ACME CORP BRANCH 01", "1"),
        ("ACME CORP BRANCH 2", "2"),
        ("STORE #12", "12"),
        ("STORE #01", "1"),
        ("STORE #1", "1"),
        ("ACME CORP UNIT 3", "3"),
        ("ACME CORP UNIT 5", "5"),
        ("ACME CORP BR. 04", "4"),
        ("ACME CORP BR 04", "4"),
        ("ACME CORP NO. 09", "9"),
        ("ACME SITE 15 MAKATI", "15"),
        ("ACME PLANT 7", "7"),
        ("ACME DEPOT 008", "8"),
        ("ACME OUTLET 11", "11"),
        ("ACME CORP #00", "0"),
        ("ACME CORP", ""),
        ("123 MAIN ST ACME CORP", ""),
        ("ACME 2024 HOLDINGS", ""),
        ("BROADWAY 12 CORP", ""),
        ("ACME BRANCH 1ST AVE", ""),
    ],
)
def test_branch_number_extract_sql(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, raw_name: str, expected_branch: str
) -> None:
    """Verify branch_number_extract_sql normalizes explicit branch designators without false-triggering on addresses/years."""
    expr = branch_number_extract_sql("?")
    got = ephemeral_duckdb_con.execute(f"SELECT {expr}", [raw_name]).fetchone()
    assert got == (expected_branch,)


@pytest.mark.parametrize(
    ("left_name", "right_name", "expected_conflict"),
    [
        ("ACME CORP BRANCH 1", "ACME CORP BRANCH 2", True),
        ("ACME CORP BRANCH 01", "ACME CORP BRANCH 2", True),
        ("STORE #01", "STORE #1", False),
        ("ACME UNIT 3", "ACME UNIT 5", True),
        ("ACME CORP", "ACME CORP BRANCH 1", False),
        ("ACME CORP", "ACME CORP", False),
        ("123 MAIN ST ACME", "456 MAIN ST ACME", False),
        ("ACME 2023 HOLDINGS", "ACME 2024 HOLDINGS", False),
    ],
)
def test_branch_conflict_predicate_sql(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, left_name: str, right_name: str, expected_conflict: bool
) -> None:
    """Verify branch_conflict_predicate_sql fires iff both sides have distinct non-empty branch numbers."""
    pred = branch_conflict_predicate_sql("company_name")
    got = ephemeral_duckdb_con.execute(
        f"SELECT ({pred}) FROM (SELECT ? AS company_name_l, ? AS company_name_r)", [left_name, right_name]
    ).fetchone()
    assert got == (expected_conflict,)


def test_real_splink5_linker_with_org_simhash_and_branch_gate(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify build_org_simhash_branch_comparison executes end-to-end in real Splink 5 Linker with branch separation."""
    records = [
        (1, "AYALA LAND COMMERCIAL HOLDINGS"),
        (2, "COMMERCIAL HOLDINGS AYALA LAND"),
        (3, "ACME CORP BRANCH 1"),
        (4, "ACME CORP BRANCH 2"),
        (5, "ACME CORP STORE #01"),
        (6, "ACME CORP STORE #1"),
        (7, "ACME CORP UNIT 3"),
        (8, "ACME CORP UNIT 5"),
        (9, "ACME CORP"),
        (10, "MANILA ELECTRIC COMPANY"),
        (11, "MANILA ELECTRIC COMPANY"),
        (12, "   "),
        (13, None),
    ]
    raw_tbl = pa.table(
        {
            "unique_id": pa.array([r[0] for r in records], type=pa.int64()),
            "company_name": pa.array([r[1] for r in records], type=pa.string()),
            "company_name_s2br": simhash_128_pyarrow_array([r[1] for r in records], seed=42),
        }
    )
    ephemeral_duckdb_con.register("org_entities", raw_tbl)

    cmp_cfg = build_org_simhash_branch_comparison("company_name")
    assert cmp_cfg.output_column_name == "company_name"
    assert cmp_cfg.comparison_levels[0].is_null_level is True
    assert cmp_cfg.comparison_levels[1].tf_adjustment is True
    assert cmp_cfg.comparison_levels[-2].label == "Branch number conflict"
    assert cmp_cfg.comparison_levels[-1].sql_condition == "ELSE"

    sd = compile_settings_dict(
        {
            "link_type": "dedupe_only",
            "comparisons": [cmp_cfg.model_dump()],
            "blocking_rules": ["l.unique_id < r.unique_id"],
        }
    )
    linker = create_splink_linker(ephemeral_duckdb_con, "org_entities", sd)
    preds = linker.inference.predict().as_duckdbpyrelation()
    col_idx = {name: idx for idx, name in enumerate(preds.columns)}
    by_pair = {
        (int(row[col_idx["unique_id_l"]]), int(row[col_idx["unique_id_r"]])): (
            int(row[col_idx["gamma_company_name"]]),
            float(row[col_idx["match_weight"]]),
        )
        for row in preds.fetchall()
    }

    # Gamma indices for 6 non-null levels: 5=Exact, 4=Ham<=16, 3=Ham<=28, 2=Ham<=38, 1=Branch conflict, 0=ELSE (-1=Null).
    assert by_pair[(1, 2)][0] == 4  # Reordered multi-token org -> S2_br Hamming == 0 <= 16
    assert by_pair[(10, 11)][0] == 5  # Identical company_name -> Exact match level (highest gamma)
    assert by_pair[(1, 12)][0] == -1  # Whitespace-only company_name -> Null level
    assert by_pair[(1, 13)][0] == -1  # NULL company_name -> Null level
    assert by_pair[(3, 4)][0] == 1  # ACME BRANCH 1 vs ACME BRANCH 2 -> Branch conflict!
    assert by_pair[(7, 8)][0] == 1  # ACME UNIT 3 vs ACME UNIT 5 -> Branch conflict!
    assert by_pair[(5, 6)][0] == 4  # STORE #01 vs STORE #1 -> same branch '1', NOT conflict!
    assert by_pair[(3, 9)][0] != 1  # ACME BRANCH 1 vs ACME CORP (one side omits branch) -> NOT conflict!
    assert by_pair[(1, 10)][0] == 0  # Unrelated orgs -> ELSE
    # Branch conflict match weight must be strictly below S2_br match weight!
    assert by_pair[(3, 4)][1] < by_pair[(1, 2)][1]
    assert by_pair[(3, 4)][1] < by_pair[(5, 6)][1]


def test_plan_preview_validation_and_builtin_opt_in_template(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """Verify plan_org_simhash_sql, preview_org_simhash, macro/param validation, and opt-in template registration."""
    assert ORG_SIMHASH_STEP == "org_simhash_128"
    assert ORG_SIMHASH_ALIASES == ("simhash_128", "s2_br")
    assert ORG_SIMHASH_SUFFIX == "_s2br"
    assert DEFAULT_ORG_HAMMING_THRESHOLDS == (16, 28, 38)
    assert extract_org_features("  Ayala-Land  ") == ("g:ala", "g:and", "g:aya", "g:lan", "g:yal", "w:ayala", "w:land")

    macro = MacroDefinition(
        id="m_s2br",
        name="Org S2_br",
        input_column="company_name",
        output_column="company_name_s2br",
        steps=[MacroStep(type="s2_br", params={"seed": 42})],
    )
    assert is_org_simhash_macro(macro) is True
    assert validate_org_simhash_macro(macro) == 42

    # SQL-only planning path (cur=None)
    ddls, jns, drops, d_by = list[str](), list[str](), list[str](), dict[str, tuple[str, str]]()
    out_expr = plan_org_simhash_sql(
        None,
        0,
        macro,
        '"src"."company_name"',
        'SELECT DISTINCT "src"."company_name" AS "__raw_val" FROM "src_co" AS "src"',
        ddls,
        jns,
        drops,
        d_by,
    )
    assert len(ddls) == 1
    assert len(jns) == 1
    assert len(drops) == 1
    assert out_expr.endswith('."__norm_val"')
    assert "company_name_s2br" in d_by

    # Live execution path (cur!=None)
    ephemeral_duckdb_con.execute(
        "CREATE TABLE src_co (company_name VARCHAR); INSERT INTO src_co VALUES ('AYALA LAND'), ('LAND AYALA'), (NULL);"
    )
    live_ddls, live_jns, live_drops, live_d_by = list[str](), list[str](), list[str](), dict[str, tuple[str, str]]()
    live_expr = plan_org_simhash_sql(
        ephemeral_duckdb_con,
        1,
        macro,
        '"src"."company_name"',
        'SELECT DISTINCT "src"."company_name" AS "__raw_val" FROM "src_co" AS "src"',
        live_ddls,
        live_jns,
        live_drops,
        live_d_by,
    )
    rows = ephemeral_duckdb_con.execute(
        f'SELECT "src"."company_name", {live_expr} FROM "src_co" AS "src" {" ".join(live_jns)}'
    ).fetchall()
    by_name = dict(rows)
    assert by_name["AYALA LAND"] == by_name["LAND AYALA"]
    assert by_name[None] is None
    for drop_sql in live_drops:
        ephemeral_duckdb_con.execute(drop_sql)

    # Preview helper (empty + populated)
    assert preview_org_simhash(ephemeral_duckdb_con, []).rows == []
    prev = preview_org_simhash(None, ["AYALA LAND", "LAND AYALA", None])
    assert prev.output_values[0] is not None
    assert prev.output_values[0].startswith("s2br:")
    assert prev.output_values[0] == prev.output_values[1]
    assert prev.output_values[2] is None


def test_org_simhash_validation_guards_and_builtin_opt_in_template() -> None:
    """Verify org_simhash_128 macro/param/threshold guards and opt-in builtin template isolation."""
    with pytest.raises(ValueError, match="in-place"):
        validate_org_simhash_macro(
            MacroDefinition(
                id="bad_inplace",
                name="Bad",
                input_column="company_name",
                output_column="company_name",
                steps=[MacroStep(type="org_simhash_128")],
            )
        )
    with pytest.raises(ValueError, match="Cannot chain"):
        validate_org_simhash_macro(
            MacroDefinition(
                id="bad_chain",
                name="Bad",
                input_column="company_name",
                output_column="company_name_s2br",
                steps=[MacroStep(type="org_simhash_128"), MacroStep(type="lower")],
            )
        )
    with pytest.raises(TypeError, match="mapping"):
        validate_org_simhash_params("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="integer"):
        validate_org_simhash_params({"seed": True})
    with pytest.raises(ValueError, match="out of range"):
        validate_org_simhash_params({"seed": -1})
    with pytest.raises(ValueError, match="Invalid"):
        build_org_simhash_branch_comparison("bad; DROP TABLE x")
    with pytest.raises(ValueError, match="hamming_thresholds"):
        build_org_simhash_branch_comparison("company_name", hamming_thresholds=())
    with pytest.raises(ValueError, match="Hamming threshold"):
        build_org_simhash_branch_comparison("company_name", hamming_thresholds=(0,))
    custom_tiers = build_org_simhash_branch_comparison("company_name", hamming_thresholds=(20, 40))
    assert len(custom_tiers.comparison_levels) == 6
    assert custom_tiers.comparison_levels[3].m_probability is None

    # Opt-in template exists without altering person_template or company_template
    templates = {t.id: t for t in list_builtin_templates()}
    assert "org_simhash_branch_template" in templates
    opt_in = templates["org_simhash_branch_template"]
    assert "multi-token" in opt_in.description.lower()
    assert "person names" in opt_in.description.lower()
    assert opt_in.comparisons[0].output_column_name == "company_name"
    assert "jaro_winkler_similarity" in templates["company_template"].comparisons[0].comparison_levels[0].sql_condition


def test_prop_org_simhash_algebraic_invariants() -> None:
    """Property checks (Hypothesis): empty->None, word permutation, positive scaling, and negation complement."""
    import random

    from hypothesis import given, settings
    from hypothesis import strategies as st

    m64 = (1 << 64) - 1

    @given(
        raw=st.text(
            alphabet=st.sampled_from([" ", "\t", "-", "_", "/", ".", ",", "?", "!", ";", ":"]), min_size=0, max_size=12
        )
    )
    @settings(max_examples=capped_examples(40), deadline=None)
    def _check_empty_maps_to_none(raw: str) -> None:
        assert simhash_128_from_text(raw) is None
        assert simhash_128_pyarrow_array([raw])[0].as_py() is None

    @given(
        words=st.lists(
            st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=8), min_size=1, max_size=6
        ),
        perm_seed=st.integers(0, 10_000),
    )
    @settings(max_examples=capped_examples(40), deadline=None)
    def _check_word_perm(words: list[str], perm_seed: int) -> None:
        orig = simhash_128_from_text(" ".join(words), seed=42)
        assert orig is not None
        shuf = list(words)
        random.Random(perm_seed).shuffle(shuf)
        assert simhash_128_from_text(" ".join(shuf), seed=42) == orig

    @given(
        weights=st.dictionaries(
            st.text(alphabet="abcdefghij", min_size=2, max_size=6).map(lambda s: f"w:{s}"),
            st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False).filter(
                lambda x: abs(x) > 1e-4
            ),
            min_size=1,
            max_size=8,
        ),
        scale=st.floats(min_value=0.01, max_value=100.0, allow_nan=False, allow_infinity=False),
    )
    @settings(max_examples=capped_examples(40), deadline=None)
    def _check_scale_and_negation(weights: dict[str, float], scale: float) -> None:
        sig = simhash_128_from_features(weights, seed=42)
        assert simhash_128_from_features({k: v * scale for k, v in weights.items()}, seed=42) == sig
        neg_sig = simhash_128_from_features({k: -v for k, v in weights.items()}, seed=42)
        assert neg_sig == (~sig[0] & m64, ~sig[1] & m64)
        assert simhash_128_hamming(sig, neg_sig) == 128

    _check_empty_maps_to_none()
    _check_word_perm()
    _check_scale_and_negation()


def test_prop_org_simhash_sql_parity_and_branch_conflict() -> None:
    """Property checks (Hypothesis): Python/DuckDB/PyArrow parity and branch_conflict symmetry/irreflexivity/leading-zero."""
    import duckdb
    from hypothesis import given, settings
    from hypothesis import strategies as st

    con = duckdb.connect(":memory:")
    try:

        @given(
            vals=st.lists(
                st.one_of(st.none(), st.text(alphabet="abcxyz0123 -/.,株\u041e!", min_size=0, max_size=18)),
                min_size=1,
                max_size=8,
            )
        )
        @settings(max_examples=capped_examples(25), deadline=None)
        def _check_sql_py_pa_parity(vals: list[str | None]) -> None:
            con.register("p_orgs", pa.table({"raw_name": pa.array(vals, type=pa.string())}))
            sql = compile_org_simhash_sql('SELECT DISTINCT "raw_name" AS "__raw_val" FROM "p_orgs"', seed=42)
            sql_map = {r: (None if s is None else (int(s["lo"]), int(s["hi"]))) for r, s in con.execute(sql).fetchall()}
            pa_arr = simhash_128_pyarrow_array(vals, seed=42)
            for idx, v in enumerate(vals):
                py_s = simhash_128_from_text(v, seed=42)
                pa_v = pa_arr[idx].as_py()
                assert sql_map[v] == py_s
                assert (None if pa_v is None else (int(pa_v["lo"]), int(pa_v["hi"]))) == py_s
            con.unregister("p_orgs")

        pred = branch_conflict_predicate_sql("company_name")

        @given(b1=st.integers(1, 99), b2=st.integers(1, 99), zeros1=st.integers(0, 3), zeros2=st.integers(0, 3))
        @settings(max_examples=capped_examples(30), deadline=None)
        def _check_branch_conflict(b1: int, b2: int, zeros1: int, zeros2: int) -> None:
            n1 = f"ACME BRANCH {'0' * zeros1}{b1}"
            n2 = f"ACME BRANCH {'0' * zeros2}{b2}"
            c_lr = con.execute(
                f"SELECT ({pred}) FROM (SELECT ? AS company_name_l, ? AS company_name_r)", [n1, n2]
            ).fetchone()
            c_rl = con.execute(
                f"SELECT ({pred}) FROM (SELECT ? AS company_name_l, ? AS company_name_r)", [n2, n1]
            ).fetchone()
            c_self = con.execute(
                f"SELECT ({pred}) FROM (SELECT ? AS company_name_l, ? AS company_name_r)", [n1, n1]
            ).fetchone()
            assert c_lr == c_rl == (b1 != b2,)
            assert c_self == (False,)

        _check_sql_py_pa_parity()
        _check_branch_conflict()
    finally:
        con.close()


def test_org_simhash_monte_carlo_charikar_angle_and_variance() -> None:
    """Monte Carlo (R=250): Charikar agreement unbiasedness, Bin(128, p) variance, and 128-bit balance chi-square."""
    trials = 250
    bit_ones = [0] * 128
    for shared_count in (0, 5, 10, 15, 18):
        cos_val = shared_count / 20.0
        p_true = 1.0 - math.acos(cos_val) / math.pi
        agrs: list[float] = []
        for t in range(trials):
            shared = [f"mc_{shared_count}_{t}_s{i}" for i in range(shared_count)]
            u_vec = dict.fromkeys([*shared, *(f"mc_{shared_count}_{t}_u{i}" for i in range(20 - shared_count))], 1.0)
            v_vec = dict.fromkeys([*shared, *(f"mc_{shared_count}_{t}_v{i}" for i in range(20 - shared_count))], 1.0)
            su = simhash_128_from_features(u_vec, seed=42)
            sv = simhash_128_from_features(v_vec, seed=42)
            agrs.append((128 - simhash_128_hamming(su, sv)) / 128.0)
            if shared_count == 0:
                for b in range(64):
                    bit_ones[b] += (su[0] >> b) & 1
                    bit_ones[64 + b] += (su[1] >> b) & 1
        mean_agr = sum(agrs) / trials
        theo_var = p_true * (1.0 - p_true) / 128.0
        se = math.sqrt(theo_var / trials)
        emp_var = sum((a - mean_agr) ** 2 for a in agrs) / (trials - 1)
        assert abs(mean_agr - p_true) <= 3.0 * se
        assert 0.65 * theo_var <= emp_var <= 1.45 * theo_var
    # Per-bit balance chi-square across all 128 bits (df=128, 99.9% upper bound ~185)
    exp_ones = trials / 2.0
    chi2 = sum(((c - exp_ones) ** 2) / (trials * 0.25) for c in bit_ones)
    assert chi2 < 185.0


def test_simhash_determinism_and_pythonhashseed_independence() -> None:
    """Verify S2_br signatures are bit-for-bit deterministic across runs and PYTHONHASHSEED values."""
    sample = "AYALA LAND COMMERCIAL HOLDINGS CORP"
    reordered = "COMMERCIAL HOLDINGS CORP AYALA LAND"
    s1 = simhash_128_from_text(sample, seed=42)
    s2 = simhash_128_from_text(sample, seed=42)
    s_reordered = simhash_128_from_text(reordered, seed=42)
    s_other_seed = simhash_128_from_text(sample, seed=99)

    assert s1 is not None
    assert s2 is not None
    assert s_reordered is not None
    assert s_other_seed is not None
    assert s1 == s2
    assert s1 == s_reordered
    assert simhash_128_hamming(s1, s_reordered) == 0
    assert s1 != s_other_seed
    assert simhash_128_from_text(None) is None
    assert simhash_128_from_text("   ---   ") is None
    assert simhash_128_from_text("株式会社ソニー") is not None
    assert simhash_128_from_text("\u041e\u041e\u041e \u0420\u043e\u043c\u0430\u0448\u043a\u0430") is not None
    assert simhash_128_from_features({}) == (0, 0)
    assert simhash_128_from_features({"w:acme": 0.0}) == (0, 0)
    for bad_w in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="finite"):
            simhash_128_from_features({"w:acme": bad_w})

    # Confirm PYTHONHASHSEED-independence in isolated child interpreters.
    code = (
        "from fused_engine.normalize.org_signature import simhash_128_from_text; "
        f"print(simhash_128_from_text({sample!r}, seed=42))"
    )
    outputs: list[str] = []
    for hash_seed in ("1", "987654321"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
        outputs.append(proc.stdout.strip())
    assert outputs[0] == outputs[1] == repr(s1)


def test_pr43_22_turkish_dotted_i_python_pyarrow_duckdb_parity(ephemeral_duckdb_con: duckdb.DuckDBPyConnection) -> None:
    """PR43-22: Python, PyArrow, and DuckDB SQL SimHash must match bit-for-bit on Turkish U+0130 'İ'."""
    samples = ["Şirketi İstanbul", "İSTANBUL HOLDİNG", "I\u0307stanbul", "PEÑA CAFÉ", "株式会社ソニー", "삼성전자"]
    ephemeral_duckdb_con.register("tr_orgs", pa.table({"raw_name": pa.array(samples, type=pa.string())}))
    sql = compile_org_simhash_sql('SELECT DISTINCT "raw_name" AS "__raw_val" FROM "tr_orgs"', seed=42)
    sql_map = {
        r: (None if s is None else (int(s["lo"]), int(s["hi"])))
        for r, s in ephemeral_duckdb_con.execute(sql).fetchall()
    }
    pa_arr = simhash_128_pyarrow_array(samples, seed=42)
    for idx, val in enumerate(samples):
        py_sig = simhash_128_from_text(val, seed=42)
        assert py_sig is not None
        assert sql_map[val] == py_sig
        pa_val = pa_arr[idx].as_py()
        assert pa_val is not None
        assert (int(pa_val["lo"]), int(pa_val["hi"])) == py_sig


def test_pr43_28_accented_latin_folding_and_non_latin_org_signatures() -> None:
    """PR43-28: Accented Latin folds to ASCII equivalent (Hamming 0) and non-Latin orgs yield valid non-NULL signatures."""
    s_acc = simhash_128_from_text("PEÑA CAFÉ", seed=42)
    s_plain = simhash_128_from_text("PENA CAFE", seed=42)
    assert s_acc is not None
    assert s_plain is not None
    assert simhash_128_hamming(s_acc, s_plain) == 0

    s_jp = simhash_128_from_text("株式会社ソニー", seed=42)
    s_cyr = simhash_128_from_text("\u041e\u041e\u041e \u0420\u043e\u043c\u0430\u0448\u043a\u0430", seed=42)
    assert s_jp is not None
    assert s_cyr is not None
    assert simhash_128_hamming(s_jp, s_cyr) > 28


def test_pr43_29_generic_suffix_and_length_weighting_separates_unrelated_orgs() -> None:
    """PR43-29: Length-normalized & corporate-suffix downweighted features separate unrelated orgs sharing suffixes."""
    s_ibm = simhash_128_from_text("IBM INCORPORATED", seed=42)
    s_xyz = simhash_128_from_text("XYZ INCORPORATED", seed=42)
    assert s_ibm is not None
    assert s_xyz is not None
    assert simhash_128_hamming(s_ibm, s_xyz) > 38

    s_abc = simhash_128_from_text("ABC ENTERPRISES", seed=42)
    s_def = simhash_128_from_text("DEF ENTERPRISES", seed=42)
    assert s_abc is not None
    assert s_def is not None
    assert simhash_128_hamming(s_abc, s_def) > 38


def test_pr43_30_branch_gamma_order_multi_branch_extract_and_float_threshold_rejection(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """PR43-30: Exact match outranks Branch conflict in gamma order, multi-branch tokens detect UNIT 2 vs UNIT 3, and float thresholds fail."""
    with pytest.raises(ValueError, match="Hamming threshold"):
        build_org_simhash_branch_comparison("company_name", hamming_thresholds=(16.5,))  # type: ignore[arg-type]

    pred = branch_conflict_predicate_sql("company_name")
    got = ephemeral_duckdb_con.execute(
        f"SELECT ({pred}) FROM (SELECT 'ACME BRANCH 1 UNIT 2' AS company_name_l, 'ACME BRANCH 1 UNIT 3' AS company_name_r)"
    ).fetchone()
    assert got == (True,)

    cmp_cfg = build_org_simhash_branch_comparison("company_name")
    labels = [lv.label for lv in cmp_cfg.comparison_levels]
    assert labels.index("Exact match on company_name") < labels.index("Branch number conflict")
    assert labels.index("Branch number conflict") < labels.index("All other comparisons")


def test_pr43_97_extreme_weight_scale_invariance_and_raw_col_lo_no_alias_collision(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """PR43-97: Feature weights at 1e308 preserve scale invariance (Hamming 0) and raw_col='__lo' never collides with CTE aliases."""
    base = {"w:acme": 1.0, "w:corp": 0.5, "g:acm": 0.75}
    huge = {k: v * 1e308 for k, v in base.items()}
    sig_base = simhash_128_from_features(base, seed=42)
    sig_huge = simhash_128_from_features(huge, seed=42)
    assert simhash_128_hamming(sig_base, sig_huge) == 0

    ephemeral_duckdb_con.execute(
        "CREATE TABLE tbl_lo (\"__lo\" VARCHAR); INSERT INTO tbl_lo VALUES ('ACME CORP'), (NULL);"
    )
    sql = compile_org_simhash_sql('SELECT DISTINCT "__lo" FROM "tbl_lo"', seed=42, raw_col="__lo", out_col="__hi")
    rows = dict(ephemeral_duckdb_con.execute(sql).fetchall())
    py_sig = simhash_128_from_text("ACME CORP", seed=42)
    assert py_sig is not None
    assert rows["ACME CORP"] == {"lo": py_sig[0], "hi": py_sig[1]}
    assert rows[None] is None


def test_org_simhash_golden_vectors_and_generic_token_weights() -> None:
    """Verify exact generic-token weight calibration (0.25) and pinned 128-bit golden signatures."""
    assert extract_org_feature_weights("inc") == {"w:inc": 0.25, "g:inc": 0.25}
    assert extract_org_feature_weights("co") == {"w:co": 0.125}
    assert extract_org_feature_weights("in") == {"w:in": 0.5}
    assert simhash_128_from_text("AYALA LAND COMMERCIAL HOLDINGS", seed=42) == (
        10000759477126442885,
        10647176661307046325,
    )
    assert simhash_128_from_features(["w:acme", "w:corp"], seed=42) == (8119630470955268164, 14708730776525379924)
    assert simhash_128_from_features({"w:acme": 1.0, "w:corp": 1.0}, seed=42) == (
        8119630470955268164,
        14708730776525379924,
    )


def test_org_simhash_duck_enabled_keyword_args_and_preview_cleanup(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify duck-typed steps without .enabled, keyword-first-arg calls, and preview view cleanup."""
    from types import SimpleNamespace

    duck_macro: Any = SimpleNamespace(
        id="m_duck_s2",
        name="DuckS2",
        input_column="company_name",
        output_column="company_name_s2br",
        steps=[SimpleNamespace(type="org_simhash_128", params={})],
    )
    assert is_org_simhash_macro(duck_macro) is True
    assert validate_org_simhash_macro(duck_macro) == 42

    expected = simhash_128_from_text("ACME CORP", seed=42)
    assert expected is not None
    assert simhash_128_from_text(text="ACME CORP", seed=42) == expected
    assert simhash_128_from_features(features=["w:acme", "w:corp"], seed=42) == (
        8119630470955268164,
        14708730776525379924,
    )
    pa_kw = simhash_128_pyarrow_array(values=["ACME CORP"], seed=42)
    assert (int(pa_kw[0].as_py()["lo"]), int(pa_kw[0].as_py()["hi"])) == expected
    assert '"__s2br_in"' in compile_org_simhash_sql(
        distinct_source_sql='SELECT DISTINCT "x" AS "__raw_val" FROM t', seed=42
    )

    prev = preview_org_simhash(ephemeral_duckdb_con, ["AYALA LAND"])
    assert prev.output_values[0] is not None
    leftovers = ephemeral_duckdb_con.execute(
        "SELECT table_name FROM information_schema.tables WHERE starts_with(table_name, '__fuse_s2br_prev_')"
    ).fetchall()
    assert leftovers == []
