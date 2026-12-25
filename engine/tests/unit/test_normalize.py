"""Unit tests for normalization (NFKC, UTS #39 confusables, ISO 8601, E.164, RFC 5321, P-07 @distinct_values, and normalize jobs)."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import duckdb
import pytest

from fused_engine.jobs.context import JobContext
from fused_engine.jobs.manager import JobManager
from fused_engine.libraries import SynonymStore
from fused_engine.normalize import (
    DISTINCT_EVAL_OPS,
    STEP_ALIASES,
    STEP_REGISTRY,
    MacroCompiler,
    _exec_source_norm_sql,
    _has_non_spillable_or_heavy_op,
    _norm_one,
    _resolve_norm_inputs,
    _write_norm_parquet,
    double_metaphone,
    is_array_step,
    materialize_source_norm,
    materialize_table_macros,
    normalize_step_type,
    preview_macro_transformations,
    register_phonetic_udfs,
    run_normalize_job,
    soundex,
    submit_normalize_job,
    validate_step,
)
from fused_engine.normalize import compiler as norm_compiler
from fused_engine.normalize import pyarrow_exec as norm_pa
from fused_engine.normalize import runner as norm_runner
from fused_engine.profile import profile_column_metrics_and_junk
from fused_engine.schemas import MacroDefinition, MacroStep
from fused_engine.sqlutil import ReadOnlySQLViolationError, register_sql_macros
from fused_engine.storage.models import Job, JobCheckpoint
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from collections.abc import Generator


@pytest.fixture
def norm_con() -> Generator[duckdb.DuckDBPyConnection, None, None]:
    con = duckdb.connect(":memory:")
    register_phonetic_udfs(con)
    register_sql_macros(con)
    try:
        yield con
    finally:
        con.close()


def _macro(mid: str, name: str, inp: str, out: str, steps_list: list[str]) -> MacroDefinition:
    return MacroDefinition(
        id=mid, name=name, input_column=inp, output_column=out, steps=[MacroStep(type=s) for s in steps_list]
    )


def test_nfkc_iso_dates_e164_phones_rfc5321_emails_and_uts39(norm_con: duckdb.DuckDBPyConnection) -> None:
    """Verify UAX #15 NFKC, ISO 8601 dates, E.164 phones, RFC 5321 emails, and UTS #39 mixed_script_count."""
    cases: tuple[tuple[str, str, dict[str, Any], str | None], ...] = (
        ("nfkc", "'\ufb01le'", {}, "file"),
        ("nfkc", "'\uff41\uff42\uff43'", {}, "abc"),
        ("nfkc", "' \u00a0hello\u200b \ufeffworld  '", {}, "hello world"),
        ("nfkc", "NULL", {}, None),
        ("strip_accents", "'Hélène François Muñoz'", {}, "Helene Francois Munoz"),
        ("token_sort", "'Corp Acme Global'", {}, "Acme Corp Global"),
        ("date_iso", "'1985-04-12'", {}, "1985-04-12"),
        ("date_iso", "'not-a-date'", {}, None),
        ("email_rfc5321", "'  Alice+News@Example.COM  '", {"strip_tag": "false"}, "alice+news@example.com"),
        ("email_rfc5321", "'  Alice+News@Example.COM  '", {"strip_tag": "true"}, "alice@example.com"),
    )
    for step_name, sql_lit, params, expected in cases:
        expr, _ = MacroCompiler._compile_step(step_name, sql_lit, params)
        assert norm_con.execute(f"SELECT {expr}").fetchone() == (expected,)

    assert {"phone_e164", "phone", "phone_standardize", "e164"} <= set(DISTINCT_EVAL_OPS)
    phone_cases = (
        ("020 7946 0921 ext 42", "GB", "+442079460921"),
        ("02 9876 5432", "AU", "+61298765432"),
        ("(555) 123-4567 ext. 123", "US", "+15551234567"),
        ("030 12345678 #99", "DE", "+493012345678"),
        ("03-1234-5678 ext. 123", "JP", "+81312345678"),
        ("(11) 98765-4321 ext. 123", "BR", "+5511987654321"),
        ("123", "US", None),
        ("", "GB", None),
    )
    for raw_phone, cc, exp_phone in phone_cases:
        pm = MacroDefinition(
            id=f"m_ph_{cc}",
            name="Phone",
            input_column="ph",
            output_column="ph_out",
            steps=[MacroStep(type="phone_e164", params={"country": cc})],
        )
        assert preview_macro_transformations(pm, [raw_phone], con=norm_con).output_values == [exp_phone]

    norm_con.execute(
        "CREATE TABLE tuts (v VARCHAR); INSERT INTO tuts VALUES ('\u0420aypal'),('Micr\u03bfsoft'),('Apple'),('\u041c\u043e\u0441\u043a\u0432\u0430'),('\ufeffbom'),('Latin\u0500Mix');"
    )
    _, junk = profile_column_metrics_and_junk(norm_con, "tuts", "v")
    assert junk.mixed_script_count == 3
    assert junk.control_char_count == 1


def test_pyarrow_distinct_values_nfkc_phone_and_phonetic_fallback_without_numpy(
    temp_project_store: ProjectStore,
) -> None:
    """Verify PyArrow @distinct_values evaluates NFKC, E.164 phones, double_metaphone, and soundex with zero numpy UDFs (even without splink_udfs)."""
    bare_con = duckdb.connect(":memory:")
    try:
        bare_con.execute(
            "CREATE TABLE src_pa AS SELECT 1 AS __row, '\ufb01le \u00b2\u2460' AS txt, '020 7946 0921 ext 42' AS ph, 'Smith' AS sn "
            "UNION ALL SELECT 2, ' \u00a0hello\u200b \ufeffworld  ', '123', 'Schmidt' "
            "UNION ALL SELECT 3, NULL, NULL, NULL"
        )
        macros = [
            _macro("m_nf", "NFKC", "txt", "txt_nf", ["nfkc"]),
            MacroDefinition(
                id="m_ph",
                name="Phone",
                input_column="ph",
                output_column="ph_e164",
                steps=[MacroStep(type="trim"), MacroStep(type="phone_e164", params={"country": "GB"})],
            ),
            _macro("m_dm", "DM", "sn", "sn_dm", ["double_metaphone"]),
            MacroDefinition(
                id="m_dmp",
                name="DMPrim",
                input_column="sn",
                output_column="sn_dmp",
                steps=[MacroStep(type="double_metaphone", params={"return_mode": "primary"}), MacroStep(type="lower")],
            ),
            _macro("m_sx", "SX", "sn", "sn_sx", ["soundex"]),
        ]
        assert materialize_source_norm(temp_project_store, bare_con, "pa", macros) == 3
        rows = bare_con.execute("SELECT txt_nf, ph_e164, sn_dm, sn_dmp, sn_sx FROM norm_pa ORDER BY __row").fetchall()
        assert rows == [
            ("file 21", "+442079460921", ["SM0", "XMT"], "sm0", "S530"),
            ("hello world", None, ["XMT", "SMT"], "xmt", "S530"),
            (None, None, None, None, None),
        ]
    finally:
        bare_con.close()


def test_pyarrow_sibling_custom_sql_before_after_and_chained_downstream(temp_project_store: ProjectStore) -> None:
    """Verify sibling custom_sql before phone_e164 and chained downstream PyArrow/distinct macros never emit removed fuse_phone_e164 SQL."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE src_sib_pa AS SELECT 1 AS __row, '555-123-4567' AS phone, 'US' AS country UNION ALL SELECT 2, '020 7946 0921', 'GB'"
    )

    m_before = MacroDefinition(
        id="m_sib_before",
        name="PrefixThenE164",
        input_column="phone",
        output_column="phone_intl",
        steps=[
            MacroStep(
                type="custom_sql",
                params={"sql_expression": "CASE WHEN country = 'US' THEN '+1 ' || {col} ELSE '+44 ' || {col} END"},
            ),
            MacroStep(type="phone_e164", params={"country": ""}),
        ],
    )
    m_after = MacroDefinition(
        id="m_sib_after",
        name="E164ThenTag",
        input_column="phone",
        output_column="phone_tagged",
        steps=[
            MacroStep(type="phone_e164", params={"country": "US"}),
            MacroStep(type="custom_sql", params={"sql_expression": "COALESCE({col}, 'NONE') || '-' || country"}),
        ],
    )
    m_down_nfkc = _macro("m_down_nfkc", "DownNfkc", "phone_tagged", "phone_tagged_nf", ["nfkc"])
    m_down_dm = _macro("m_down_dm", "DownDM", "phone_tagged", "phone_tagged_dm", ["double_metaphone"])
    m_p1 = MacroDefinition(
        id="m_p1",
        name="P1",
        input_column="phone",
        output_column="p_us",
        steps=[MacroStep(type="phone_e164", params={"country": "US"})],
    )
    m_p2 = MacroDefinition(
        id="m_p2",
        name="P2",
        input_column="p_us",
        output_column="p_us_cc",
        steps=[MacroStep(type="custom_sql", params={"sql_expression": "COALESCE({col}, 'NONE') || ' ' || country"})],
    )
    m_p3 = _macro("m_p3", "P3", "p_us_cc", "p_us_sorted", ["token_sort"])
    m_p4 = _macro("m_p4", "P4", "p_us_cc", "p_us_nf", ["nfkc"])

    assert (
        materialize_source_norm(
            temp_project_store, con, "sib_pa", [m_before, m_after, m_down_nfkc, m_down_dm, m_p1, m_p2, m_p3, m_p4]
        )
        == 2
    )
    rows = con.execute(
        "SELECT phone_intl, phone_tagged, phone_tagged_nf, p_us_sorted, p_us_nf FROM norm_sib_pa ORDER BY __row"
    ).fetchall()
    assert rows == [
        ("+15551234567", "+15551234567-US", "+15551234567-US", "+15551234567 US", "+15551234567 US"),
        ("+442079460921", "NONE-GB", "NONE-GB", "GB NONE", "NONE GB"),
    ]
    assert con.execute("SELECT phone_tagged_dm FROM norm_sib_pa WHERE __row = 2").fetchone() == (["NNKP"],)


def test_distinct_values_evaluation_sql_injection_and_phonetics(
    norm_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore
) -> None:
    """Verify P-07 @distinct_values hash-join evaluation, SQL injection defense, phonetics, and normalize runner."""
    for bad_sql in (
        "1=1; DROP TABLE users",
        "col); DROP TABLE users; --",
        "id IN (SELECT id FROM read_parquet('x.parquet'))",
    ):
        with pytest.raises((ValueError, ReadOnlySQLViolationError)):
            MacroCompiler._compile_step("custom_sql", "col", {"sql_expression": bad_sql})

    bad_steps: tuple[tuple[str, dict[str, Any], type[Exception]], ...] = (
        ("nonexistent_step", {}, ValueError),
        ("trim", {"side": "middle"}, ValueError),
        ("regex_extract", {"group": -1}, ValueError),
        ("double_metaphone", {"return_mode": "invalid"}, ValueError),
        ("custom_sql", {"sql_expression": "   "}, ValueError),
        ("phone_e164", {"country": 44}, TypeError),
    )
    for bad_step, bad_p, exc_cls in bad_steps:
        with pytest.raises(exc_cls, match=r".+"):
            validate_step(bad_step, bad_p)

    norm_con.execute(
        "CREATE TABLE src_co AS SELECT 1 AS __row, 'Acme Corp' AS name UNION ALL SELECT 2, 'Acme Corp' UNION ALL SELECT 3, 'Globex'"
    )
    sql_dm = MacroCompiler.compile_table_materialization_sql(
        "co", [_macro("md", "D", "name", "nd", ["double_metaphone"])], ["__row", "name"]
    )
    assert all(
        tok in sql_dm
        for tok in (
            'CREATE OR REPLACE TEMP TABLE "__dict_',
            "SELECT DISTINCT",
            'LEFT JOIN "__dict_',
            'DROP TABLE IF EXISTS "__dict_',
        )
    )
    norm_con.execute(sql_dm)
    assert norm_con.execute("SELECT nd FROM norm_co WHERE __row = 1").fetchone() == (["AKM KRP"],)

    sql_low_card = MacroCompiler.compile_table_materialization_sql(
        "co", [_macro("ml", "L", "name", "nl", ["lower"])], ["__row", "name"], distinct_ratios={"name": 0.15}
    )
    assert 'CREATE OR REPLACE TEMP TABLE "__dict_' in sql_low_card

    md_dis = MacroDefinition(
        id="md2",
        name="md2",
        input_column="name",
        output_column="name",
        steps=[MacroStep(type="soundex", enabled=False), MacroStep(type="lower")],
    )
    assert "__dict_" not in MacroCompiler.compile_table_materialization_sql(
        "co", [md_dis], ["__row", "name"], distinct_ratios={"name": 0.5}
    )

    assert double_metaphone("Smith") == ["SM0", "XMT"]
    assert double_metaphone("Schmidt") == ["XMT", "SMT"]
    assert soundex("Robert") == "R163"
    assert soundex("Rupert") == "R163"
    assert soundex("12345") == ""
    pv = preview_macro_transformations(
        _macro("tu", "TU", "name", "nu", ["trim", "upper"]), ["  alice  ", None], con=norm_con
    )
    assert pv.output_values == ["ALICE", None]
    assert pv.rows[0].diff_segments == []

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_cust AS SELECT 1 AS __row, ' alice ' AS fn, 'Smith' AS sn")
    jm = JobManager()
    try:
        jid = submit_normalize_job(
            jm,
            temp_project_store,
            "cust",
            [_macro("m1", "F", "fn", "fn", ["trim", "title"]), _macro("m2", "S", "sn", "sn_dm", ["double_metaphone"])],
        )
        assert jm.wait_for_store_idle(temp_project_store, timeout=10.0)
        with temp_project_store.get_sqlite_session() as s:
            jb = s.get(Job, jid)
            assert jb is not None
            assert jb.status == "done"
        assert con.execute("SELECT fn, sn_dm FROM norm_cust WHERE __row = 1").fetchone() == ("Alice", ["SM0", "XMT"])
    finally:
        jm.shutdown()


def test_norm_01_macro_on_numeric_and_date_columns_casts_to_varchar(norm_con: duckdb.DuckDBPyConnection) -> None:
    """Verify NORM-01: Macros on non-string columns (e.g. INT, DATE, DOUBLE) cast safely without BinderException."""
    norm_con.execute(
        "CREATE TABLE src_mixed AS SELECT 1 AS id, 42 AS age, 98.6 AS score, DATE '1990-01-15' AS birth_date;"
    )
    m_age = MacroDefinition(
        id="m_age",
        name="Age Clean",
        input_column="age",
        output_column="age_clean",
        steps=[MacroStep(type="trim"), MacroStep(type="lower")],
    )
    m_date = MacroDefinition(
        id="m_date",
        name="Birth Year",
        input_column="birth_date",
        output_column="birth_year",
        steps=[MacroStep(type="substring", params={"start": 1, "length": 4})],
    )
    m_snd = MacroDefinition(
        id="m_snd", name="Age Soundex", input_column="age", output_column="age_snd", steps=[MacroStep(type="soundex")]
    )
    m_score = MacroDefinition(
        id="m_score",
        name="Score Metaphone",
        input_column="score",
        output_column="score_dm",
        steps=[MacroStep(type="double_metaphone")],
    )
    sql = MacroCompiler.compile_table_materialization_sql(
        "mixed", [m_age, m_date, m_snd, m_score], ["id", "age", "score", "birth_date"]
    )
    norm_con.execute(sql)
    res = norm_con.execute("SELECT age_clean, birth_year, age_snd, score_dm FROM norm_mixed WHERE id = 1").fetchone()
    assert res == ("42", "1990", "0000", [])

    step_sql, is_arr = MacroCompiler._compile_step("lower", "age")
    assert not is_arr
    assert norm_con.execute(f"SELECT {step_sql} FROM (SELECT 100 AS age)").fetchone() == ("100",)


def test_norm_02_persist_failure_propagates_and_cleans_tmp(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify NORM-02: Failure to write norm cache raises and cleans up temp files rather than silently continuing."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE norm_failing (x INT); INSERT INTO norm_failing VALUES (1);")

    tmp_marker = temp_project_store.cache_dir / "norm_failing.parquet.1234.tmp"
    tmp_marker.write_text("partial tmp", encoding="utf-8")
    assert tmp_marker.exists()

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("Disk full simulation")

    monkeypatch.setattr(temp_project_store, "write_parquet_atomic", _boom)

    with pytest.raises(OSError, match="Disk full simulation"):
        _write_norm_parquet(temp_project_store, con, "failing", "SELECT * FROM norm_failing")

    assert not list(temp_project_store.cache_dir.glob("norm_failing.parquet.*.tmp"))


def test_norm_03_macro_step_params_none_coercion() -> None:
    """Verify NORM-03: MacroStep with params=None does not raise TypeError or AttributeError."""
    step1 = MacroStep(type="trim")
    object.__setattr__(step1, "params", None)
    step2 = MacroStep(type="lower")
    object.__setattr__(step2, "params", None)
    macro = MacroDefinition(
        id="m_none", name="None Params Test", input_column="col_a", output_column="col_b", steps=[step1, step2]
    )
    compiled = MacroCompiler.compile(macro)
    assert "TRIM" in compiled
    assert "LOWER" in compiled

    step_sql, is_arr = MacroCompiler._compile_step("upper", "col_a", params=None)
    assert not is_arr
    assert "UPPER" in step_sql


def test_norm_04_array_step_chaining_validation() -> None:
    """Verify NORM-04: Array-producing steps cannot be chained with subsequent steps unless return_mode='primary'."""
    m_invalid = MacroDefinition(
        id="m_inv",
        name="Invalid Chain",
        input_column="name",
        output_column="name_out",
        steps=[MacroStep(type="double_metaphone"), MacroStep(type="lower")],
    )
    with pytest.raises(ValueError, match="Cannot chain step 'lower' after array-producing step 'double_metaphone'"):
        MacroCompiler.compile(m_invalid)

    m_invalid_double = MacroDefinition(
        id="m_inv2",
        name="Invalid Double Array",
        input_column="name",
        output_column="name_out",
        steps=[MacroStep(type="double_metaphone"), MacroStep(type="double_metaphone")],
    )
    with pytest.raises(ValueError, match="Cannot chain step 'double_metaphone' after array-producing step"):
        MacroCompiler.compile(m_invalid_double)

    m_valid_primary = MacroDefinition(
        id="m_vp",
        name="Valid Primary Chain",
        input_column="name",
        output_column="name_out",
        steps=[MacroStep(type="double_metaphone", params={"return_mode": "primary"}), MacroStep(type="lower")],
    )
    compiled_primary = MacroCompiler.compile(m_valid_primary)
    assert "VARCHAR[]" not in compiled_primary
    assert "VARCHAR" in compiled_primary

    m_disabled = MacroDefinition(
        id="m_dis",
        name="Disabled Step Chain",
        input_column="name",
        output_column="name_out",
        steps=[MacroStep(type="double_metaphone"), MacroStep(type="lower", enabled=False)],
    )
    assert "VARCHAR[]" in MacroCompiler.compile(m_disabled)


def test_norm_cleanup_wildcard_overdrop(temp_project_store: ProjectStore) -> None:
    """Verify NORM-CLEANUP-WILDCARD-OVERDROP: Rollback cleanup uses starts_with and does not drop user tables matching '__dict_%'."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE asdict_users AS SELECT 1 AS id, 'alice' AS name;")
    con.execute("CREATE TABLE __dict_orphan AS SELECT 'sample' AS token;")

    with pytest.raises(duckdb.Error):
        _exec_source_norm_sql(temp_project_store, con, "dummy", [], ["id"])

    assert con.execute("SELECT COUNT(*) FROM asdict_users").fetchone() == (1,)
    tables = [
        t[0]
        for t in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE starts_with(table_name, '__dict_')"
        ).fetchall()
    ]
    assert "__dict_orphan" not in tables


def test_norm_param_explicit_none_coercion(norm_con: duckdb.DuckDBPyConnection) -> None:
    """Verify NORM-PARAM-EXPLICIT-NONE-COERCION: Explicit None values for step params fall back to defaults."""
    sub_sql, _ = MacroCompiler._compile_step("substring", "'abcdef'", {"start": None, "length": None})
    assert norm_con.execute(f"SELECT {sub_sql}").fetchone() == ("abcdef",)

    trim_sql, _ = MacroCompiler._compile_step("trim", "'  test  '", {"side": None, "characters": None})
    assert norm_con.execute(f"SELECT {trim_sql}").fetchone() == ("test",)

    cw_sql, _ = MacroCompiler._compile_step(
        "collapse_whitespace", "'  foo   bar  '", {"replacement": None, "strip_edges": None}
    )
    assert norm_con.execute(f"SELECT {cw_sql}").fetchone() == ("foo bar",)

    rr_sql, _ = MacroCompiler._compile_step(
        "regex_replace", "'a1b2'", {"pattern": "[0-9]", "replacement": None, "flags": None}
    )
    assert norm_con.execute(f"SELECT {rr_sql}").fetchone() == ("ab",)

    re_sql, _ = MacroCompiler._compile_step(
        "regex_extract", "'order-12345'", {"pattern": "order-(\\d+)", "group": None}
    )
    assert norm_con.execute(f"SELECT {re_sql}").fetchone() == ("order-12345",)

    dm_sql, _ = MacroCompiler._compile_step("double_metaphone", "'Smith'", {"return_mode": None})
    assert norm_con.execute(f"SELECT {dm_sql}").fetchone() == (["SM0", "XMT"],)

    ni_sql, _ = MacroCompiler._compile_step("null_if", "'hello'", {"values": None})
    assert norm_con.execute(f"SELECT {ni_sql}").fetchone() == ("hello",)


def test_norm_synonym_mapping_none_coercion(temp_project_store: ProjectStore) -> None:
    """Verify NORM-SYNONYM-MAPPING-NONE-COERCION: null or empty mapping dicts fall back to SynonymStore."""
    st = SynonymStore(temp_project_store)
    st.create_synonym("company_suffixes", "corp", "Corporation", scope="project")

    step_sql_none, _ = MacroCompiler._compile_step(
        "synonym_replace", "col_a", params={"category": "company_suffixes", "mapping": None}, synonym_store=st
    )
    assert "Corporation" in step_sql_none

    step_sql_empty, _ = MacroCompiler._compile_step(
        "synonym_replace", "col_a", params={"category": "company_suffixes", "mapping": {}}, synonym_store=st
    )
    assert "Corporation" in step_sql_empty

    step_sql_omitted, _ = MacroCompiler._compile_step(
        "synonym_replace", "col_a", params={"category": "company_suffixes"}, synonym_store=st
    )
    assert "Corporation" in step_sql_omitted

    step_sql_custom, _ = MacroCompiler._compile_step(
        "synonym_replace",
        "col_a",
        params={"category": "company_suffixes", "mapping": {"corp": "CustomCorp"}},
        synonym_store=st,
    )
    assert "CustomCorp" in step_sql_custom


def test_distinct_values_custom_sql_null_mapping_matches_preview(norm_con: duckdb.DuckDBPyConnection) -> None:
    """Verify @distinct_values omits NULL short-circuit when an enabled custom_sql step maps NULLs."""
    norm_con.execute("CREATE TABLE src_nulls AS SELECT 1 AS __row, 'Alice' AS v UNION ALL SELECT 2, NULL")
    m_custom = MacroDefinition(
        id="mc1",
        name="Coalesce",
        input_column="v",
        output_column="v_out",
        steps=[MacroStep(type="custom_sql", params={"sql_expression": "COALESCE({col}, 'MISSING')"})],
    )
    sql_custom = MacroCompiler.compile_table_materialization_sql(
        "nulls", [m_custom], ["__row", "v"], distinct_ratios={"v": 0.1}
    )
    assert "__dict_" in sql_custom
    norm_con.execute(sql_custom)
    mat_vals = [r[0] for r in norm_con.execute("SELECT v_out FROM norm_nulls ORDER BY __row").fetchall()]
    pv_vals = preview_macro_transformations(m_custom, ["Alice", None], con=norm_con).output_values
    assert mat_vals == ["Alice", "MISSING"]
    assert pv_vals == ["Alice", "MISSING"]

    m_chain = MacroDefinition(
        id="mc2",
        name="NfkcCoalesce",
        input_column="v",
        output_column="v_out2",
        steps=[
            MacroStep(type="nfkc"),
            MacroStep(type="custom_sql", params={"sql_expression": "COALESCE({col}, 'MISSING')"}),
        ],
    )
    sql_chain = MacroCompiler.compile_table_materialization_sql("nulls", [m_chain], ["__row", "v"])
    assert "__dict_" in sql_chain
    norm_con.execute(sql_chain)
    assert [r[0] for r in norm_con.execute("SELECT v_out2 FROM norm_nulls ORDER BY __row").fetchall()] == [
        "Alice",
        "MISSING",
    ]


def test_null_if_empty_string_and_substring_zero_length(norm_con: duckdb.DuckDBPyConnection) -> None:
    """Verify null_if(values='') and substring(length=0) SQL compilation."""
    null_expr, _ = MacroCompiler._compile_step("null_if", "raw_v", {"values": ""})
    assert norm_con.execute(f"SELECT {null_expr} FROM (SELECT '' AS raw_v)").fetchone() == (None,)
    assert norm_con.execute(f"SELECT {null_expr} FROM (SELECT 'keep' AS raw_v)").fetchone() == ("keep",)

    sub_expr, _ = MacroCompiler._compile_step("substring", "raw_v", {"start": 1, "length": 0})
    assert ", 0)" in sub_expr
    assert norm_con.execute(f"SELECT {sub_expr} FROM (SELECT 'hello' AS raw_v)").fetchone() == ("",)


def test_nonspillable_ast_nodes_trigger_distinct_values() -> None:
    """Verify ArraySort, ArrayFilter, and Transform AST nodes are detected as non-spillable ops."""
    for fn_sql in (
        "array_to_string(list_sort(str_split({col}, ' ')), ' ')",
        "array_to_string(array_sort(str_split({col}, ' ')), ' ')",
        "array_to_string(list_filter(str_split({col}, ' '), x -> x <> ''), ' ')",
        "array_to_string(array_filter(str_split({col}, ' '), x -> x <> ''), ' ')",
        "array_to_string(list_transform(str_split({col}, ' '), x -> LOWER(x)), ' ')",
        "array_transform(str_split({col}, ' '), x -> upper(x))",
    ):
        macro = MacroDefinition(
            id="m_ast",
            name="AST",
            input_column="v",
            output_column="v_out",
            steps=[MacroStep(type="custom_sql", params={"sql_expression": fn_sql})],
        )
        compiled = MacroCompiler.compile(macro)
        assert _has_non_spillable_or_heavy_op(macro, compiled) is True
        mat_sql = MacroCompiler.compile_table_materialization_sql(
            "t", [macro], ["__row", "v"], distinct_ratios={"v": 0.9}
        )
        assert "__dict_" in mat_sql

    safe_macro = MacroDefinition(
        id="m_safe",
        name="Safe",
        input_column="v",
        output_column="v_out",
        steps=[MacroStep(type="custom_sql", params={"sql_expression": "UPPER({col})"})],
    )
    assert _has_non_spillable_or_heavy_op(safe_macro, MacroCompiler.compile(safe_macro)) is False
    assert "__dict_" not in MacroCompiler.compile_table_materialization_sql(
        "t", [safe_macro], ["__row", "v"], distinct_ratios={"v": 0.9}
    )


def test_token_sort_unicode_and_custom_sql_sibling_column_skips_distinct_pushdown(
    norm_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify token_sort preserves non-ASCII letters when stripping punctuation and sibling-column custom_sql skips @distinct_values pushdown."""
    norm_con.execute(
        "CREATE TABLE src_sib AS SELECT 1 AS __row, 'Berlin' AS city, 'DE' AS country UNION ALL SELECT 2, 'Berlin', 'AT'"
    )
    m_sib = MacroDefinition(
        id="msib",
        name="CityCountry",
        input_column="city",
        output_column="city_cc",
        steps=[MacroStep(type="custom_sql", params={"sql_expression": "CONCAT({col}, '-', country)"})],
    )

    ts_expr, _ = MacroCompiler._compile_step("token_sort", "'Söhne & Müller'", {"strip_punctuation": True})
    ts_low, _ = MacroCompiler._compile_step(
        "token_sort", "'Söhne & Müller!'", {"strip_punctuation": True, "to_lower": True}
    )
    mat_sql = MacroCompiler.compile_table_materialization_sql(
        "sib", [m_sib], ["__row", "city", "country"], distinct_ratios={"city": 0.05}
    )
    norm_con.execute(mat_sql)
    rows = [r[0] for r in norm_con.execute("SELECT city_cc FROM norm_sib ORDER BY __row").fetchall()]

    assert norm_con.execute(f"SELECT {ts_expr}").fetchone() == ("Müller Söhne",)
    assert norm_con.execute(f"SELECT {ts_low}").fetchone() == ("müller söhne",)
    assert "__dict_" not in mat_sql
    assert rows == ["Berlin-DE", "Berlin-AT"]


def test_topo_sort_chained_distinct_dict_propagation_and_persist_id_guard(
    norm_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore
) -> None:
    """Verify sort_macros_topologically, scalar d_by propagation across @distinct_values chains, and persist_normalized_table SAFE_IDENTIFIER_REGEX."""
    norm_con.execute("CREATE TABLE src_ch AS SELECT 1 AS __row, '\ufb01le' AS raw_n UNION ALL SELECT 2, 'smith'")
    m_nf = _macro("m_nf", "NFKC", "raw_n", "c_nf", ["nfkc"])
    m_up = _macro("m_up", "Upper", "c_nf", "c_up", ["upper"])
    m_dm = _macro("m_dm", "DMeta", "c_up", "c_dm", ["double_metaphone"])

    ordered = MacroCompiler.sort_macros_topologically([m_dm, m_up, m_nf])
    sql_chain = MacroCompiler.compile_table_materialization_sql(
        "ch", [m_dm, m_up, m_nf], ["__row", "raw_n"], distinct_ratios={"c_nf": 0.8}
    )
    norm_con.execute(sql_chain)
    res = norm_con.execute("SELECT c_nf, c_up, c_dm FROM norm_ch ORDER BY __row").fetchall()

    assert [m.id for m in ordered] == ["m_nf", "m_up", "m_dm"]
    ddls = [ln for ln in sql_chain.splitlines() if ln.startswith("CREATE OR REPLACE TEMP TABLE")]
    assert len(ddls) == 2
    assert (
        'FROM (SELECT DISTINCT CAST(UPPER(CAST("__norm_val" AS VARCHAR)) AS VARCHAR) AS "__raw_val" FROM "__dict_0_'
        in ddls[1]
    )
    assert "fuse_nfkc" not in ddls[1]
    assert res == [("file", "FILE", ["FL"]), ("smith", "SMITH", ["SM0", "XMT"])]

    for bad_src in ("", "../evil", "bad;drop", "src-hyphen"):
        with pytest.raises(ValueError, match="Invalid source identifier"):
            _write_norm_parquet(temp_project_store, norm_con, bad_src, "SELECT 1")


def test_topo_sort_inplace_after_producer_multi_writer_and_cycle_fallback(norm_con: duckdb.DuckDBPyConnection) -> None:
    """Verify producers precede in-place writers on the same output column, multi-writer ordering, and cyclic fallback."""
    norm_con.execute("CREATE TABLE src_ord AS SELECT 1 AS __row, '  alice  ' AS raw_name, 'bob' AS alt_name")
    m_in1 = _macro("m_in1", "InPlaceUpper", "clean", "clean", ["upper"])
    m_in2 = _macro("m_in2", "InPlaceSuffix", "clean", "clean", ["trim"])
    m_prod1 = _macro("m_prod1", "Prod1", "raw_name", "clean", ["trim"])
    m_prod2 = _macro("m_prod2", "Prod2", "alt_name", "clean", ["lower"])
    m_cons = _macro("m_cons", "Cons", "clean", "final", ["lower"])
    m_cyc_ab = _macro("m_ab", "AB", "col_a", "col_b", ["trim"])
    m_cyc_ba = _macro("m_ba", "BA", "col_b", "col_a", ["upper"])

    sorted_inplace_first = MacroCompiler.sort_macros_topologically([m_in1, m_prod1])
    sorted_multi = MacroCompiler.sort_macros_topologically([m_in1, m_prod1, m_in2, m_prod2, m_cons])
    sorted_cycle = MacroCompiler.sort_macros_topologically([m_cyc_ab, m_cyc_ba])
    rcols_ord, eff_ord, rts_ord = _resolve_norm_inputs(norm_con, "ord", [m_in1, m_prod1])
    norm_con.execute(MacroCompiler.compile_table_materialization_sql("ord", eff_ord, rcols_ord, None, rts_ord))

    assert [m.id for m in sorted_inplace_first] == ["m_prod1", "m_in1"]
    assert [m.id for m in sorted_multi] == ["m_prod1", "m_prod2", "m_in1", "m_in2", "m_cons"]
    assert [m.id for m in sorted_cycle] == ["m_ab", "m_ba"]
    assert norm_con.execute("SELECT clean FROM norm_ord WHERE __row = 1").fetchone() == ("ALICE",)


def test_norm_one_resumes_completed_materialize_checkpoint(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _norm_one skips re-executing materialization when materialize checkpoint is done and norm table exists."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_res AS SELECT 1 AS __row, ' alice ' AS fn UNION ALL SELECT 2, ' bob '")
    con.execute("CREATE OR REPLACE TABLE norm_res AS SELECT 1 AS __row, 'Alice' AS fn UNION ALL SELECT 2, 'Bob'")
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(Job(id="j_norm_res", kind="normalize", status="running"))
        sess.commit()
    ctx = JobContext("j_norm_res", "normalize", {"source_name": "res"}, temp_project_store, threading.Event())
    ctx.record_checkpoint("materialize", "res", output_path="norm_res", row_count=2, duration_ms=1, status="done")
    monkeypatch.setattr(
        "fused_engine.normalize.runner._exec_source_norm_sql",
        lambda *_a, **_kw: pytest.fail("must not re-execute materialize SQL"),
    )

    rows_out = _norm_one(ctx, con, "res", [_macro("m_r", "R", "fn", "fn", ["trim"])], None, 0, 3)

    assert rows_out == 2
    assert temp_project_store.get_table_count("norm_res") == 2


def test_synonym_replace_distinct_pushdown_and_d_by_chaining(norm_con: duckdb.DuckDBPyConnection) -> None:
    """Verify >=50-entry synonym_replace pushes down to @distinct_values and preserves d_by chaining while sibling custom_sql stays inline."""
    norm_con.execute(
        "CREATE TABLE src_syn60 AS SELECT 1 AS __row, 'corp syn_55' AS name, 'US' AS cc UNION ALL SELECT 2, 'corp syn_55', 'CA'"
    )
    mp60: dict[str, Any] = {"corp": "Corporation", **{f"syn_{i}": f"Canon_{i}" for i in range(60)}}
    syn_params: dict[str, Any] = {"mapping": mp60}
    m_syn = MacroDefinition(
        id="msyn",
        name="Syn60",
        input_column="name",
        output_column="c_syn",
        steps=[MacroStep(type="synonym_replace", params=syn_params)],
    )
    m_up = _macro("mup", "Up", "c_syn", "c_up", ["upper"])
    m_dm = _macro("mdm", "DM", "c_up", "c_dm", ["double_metaphone"])
    m_sib = MacroDefinition(
        id="msib_syn",
        name="SibSyn",
        input_column="name",
        output_column="c_sib",
        steps=[
            MacroStep(type="synonym_replace", params=syn_params),
            MacroStep(type="custom_sql", params={"sql_expression": "CONCAT({col}, '-', cc)"}),
        ],
    )

    sql_chain = MacroCompiler.compile_table_materialization_sql(
        "syn60", [m_syn, m_up, m_dm], ["__row", "name", "cc"], distinct_ratios={"c_syn": 0.8}
    )
    norm_con.execute(sql_chain)
    rows = norm_con.execute("SELECT c_syn, c_up, c_dm FROM norm_syn60 ORDER BY __row").fetchall()
    sql_sib = MacroCompiler.compile_table_materialization_sql(
        "syn60", [m_sib], ["__row", "name", "cc"], distinct_ratios={"name": 0.1}
    )
    norm_con.execute(sql_sib)
    sib_rows = [r[0] for r in norm_con.execute("SELECT c_sib FROM norm_syn60 ORDER BY __row").fetchall()]

    ddls = [ln for ln in sql_chain.splitlines() if ln.startswith("CREATE OR REPLACE TEMP TABLE")]
    assert len(ddls) == 2
    assert (
        'FROM (SELECT DISTINCT CAST(UPPER(CAST("__norm_val" AS VARCHAR)) AS VARCHAR) AS "__raw_val" FROM "__dict_0_'
        in ddls[1]
    )
    assert rows[0][:2] == ("Corporation Canon_55", "CORPORATION CANON_55")
    assert rows[0] == rows[1]
    assert rows[0][2]
    assert "__dict_" not in sql_sib
    assert sib_rows == ["Corporation Canon_55-US", "Corporation Canon_55-CA"]


def test_preview_macro_con_none_and_null_if_csv_string(norm_con: duckdb.DuckDBPyConnection) -> None:
    """Verify preview_macro_transformations(..., con=None) including empty input and null_if comma-separated string with quoted empty strings."""
    m_preview = MacroDefinition(
        id="mpv",
        name="PreviewNullIf",
        input_column="v",
        output_column="vo",
        steps=[
            MacroStep(type="trim"),
            MacroStep(type="null_if", params={"values": "N/A, \"\", '', UNKNOWN"}),
            MacroStep(type="upper"),
        ],
    )

    empty_res = preview_macro_transformations(m_preview, [], con=None)
    pv_res = preview_macro_transformations(m_preview, ["  alice  ", "", "N/A", "UNKNOWN", None], con=None)
    null_sql, _ = MacroCompiler._compile_step("null_if", "raw_v", {"values": "N/A, \"\", ''"})
    sql_outs = [
        r[0] if (r := norm_con.execute(f"SELECT {null_sql} FROM (SELECT ? AS raw_v)", [v]).fetchone()) else None
        for v in ("", "N/A", "keep")
    ]

    assert (empty_res.input_values, empty_res.output_values, empty_res.rows) == ([], [], [])
    assert pv_res.output_values == ["ALICE", None, None, None, None]
    assert sql_outs == [None, None, "keep"]


def test_materialize_source_with_raw_val_column_and_dict_pushdown(norm_con: duckdb.DuckDBPyConnection) -> None:
    """Verify source columns named __raw_val or __norm_val are src-qualified alongside pushed-down macros."""
    norm_con.execute("CREATE TABLE src_ambig AS SELECT 1 AS __row, '  Alice  ' AS __raw_val, 'Smith' AS name")
    m_dict = _macro("md", "DM", "name", "name_dm", ["double_metaphone"])
    m_plain = _macro("mp", "Plain", "__raw_val", "raw_clean", ["trim", "lower"])

    sql = MacroCompiler.compile_table_materialization_sql(
        "ambig", [m_dict, m_plain], ["__row", "__raw_val", "name"], distinct_ratios={"__raw_val": 0.9, "name": 0.9}
    )
    norm_con.execute(sql)
    row = norm_con.execute('SELECT "__raw_val", name_dm, raw_clean FROM norm_ambig WHERE __row = 1').fetchone()

    assert '"src"."__raw_val"' in sql
    assert row == ("  Alice  ", ["SM0", "XMT"], "alice")


def test_run_normalize_job_handles_null_config_lists(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify run_normalize_job coalesces null sources and macros lists from project.yaml without raising TypeError."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_nullcfg AS SELECT 1 AS __row, ' alice ' AS fn")
    with temp_project_store.get_sqlite_session() as sess:
        sess.add_all(
            [
                Job(id="j_nullcfg_ok", kind="normalize", status="running"),
                Job(id="j_nullcfg_err", kind="normalize", status="running"),
            ]
        )
        sess.commit()
    monkeypatch.setattr(temp_project_store, "read_config", lambda: {"sources": None, "macros": None})
    ctx_ok = JobContext("j_nullcfg_ok", "normalize", {"source_name": "nullcfg"}, temp_project_store, threading.Event())
    ctx_err = JobContext("j_nullcfg_err", "normalize", {}, temp_project_store, threading.Event())

    run_normalize_job(ctx_ok)
    assert temp_project_store.get_table_count("norm_nullcfg") == 1
    with pytest.raises(ValueError, match="No source_name provided"):
        run_normalize_job(ctx_err)


def test_inplace_array_step_rejected_diff_segments_removed_and_10k_sample_fallback(
    norm_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore
) -> None:
    """Reject scalar->VARCHAR[] in-place overwrites, verify compute_diff_segments removal, and 10k REPEATABLE approx_count_distinct fallback."""
    import fused_engine.normalize as norm_mod

    assert not hasattr(norm_mod, "compute_diff_segments")

    bad_inplace = MacroDefinition(
        id="m_bad_dm",
        name="InPlaceDM",
        input_column="first_name",
        output_column="FIRST_NAME",
        steps=[MacroStep(type="double_metaphone")],
    )
    with pytest.raises(ValueError, match="in-place"):
        MacroCompiler.compile(bad_inplace)

    ok_primary = MacroDefinition(
        id="m_ok_prim",
        name="PrimaryDM",
        input_column="first_name",
        output_column="first_name",
        steps=[MacroStep(type="double_metaphone", params={"return_mode": "primary"})],
    )
    assert "VARCHAR[]" not in MacroCompiler.compile(ok_primary)

    ok_derived = MacroDefinition(
        id="m_ok_drv",
        name="DerivedDM",
        input_column="first_name",
        output_column="first_name_dmeta",
        steps=[MacroStep(type="double_metaphone")],
    )
    assert "VARCHAR[]" in MacroCompiler.compile(ok_derived)

    norm_con.execute(
        "CREATE TABLE src_unprofiled AS SELECT range + 1 AS __row, concat('uid_', range) AS uid, concat('city_', range % 5) AS city FROM range(12000)"
    )
    m_city = _macro("m_city", "CleanCity", "city", "city_clean", ["trim", "lower"])
    m_uid = _macro("m_uid", "CleanUid", "uid", "uid_clean", ["trim", "lower"])
    rcols_u, eff_u, rts_u = _resolve_norm_inputs(norm_con, "unprofiled", [m_city, m_uid])
    sql_unprof = MacroCompiler.compile_table_materialization_sql(
        "unprofiled", eff_u, rcols_u, SynonymStore(temp_project_store), rts_u
    )
    ddls = [ln for ln in sql_unprof.splitlines() if ln.startswith("CREATE OR REPLACE TEMP TABLE")]
    assert len(ddls) == 1
    assert '"city"' in ddls[0]
    norm_con.execute(sql_unprof)
    assert norm_con.execute("SELECT COUNT(*) FROM norm_unprofiled").fetchone() == (12000,)


def test_dedupe_only_incremental_delta_normalization_and_union_by_name(temp_project_store: ProjectStore) -> None:
    """Verify dedupe_only run_normalize_job normalizes incremental_delta sources and _dedupe_input_tables keeps norm_ columns without src_ downgrade."""
    # Arrange
    from fused_engine.sqlutil import resolve_input_tables

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE TABLE src_main AS SELECT 1 AS __row, 1 AS unique_id, '  alice  ' AS fn; CREATE OR REPLACE TABLE src_inc_delta AS SELECT 1 AS __row, 2 AS unique_id, '  bob  ' AS fn;"
    )
    m_fn = _macro("m_fn_clean", "CleanFn", "fn", "fn_clean", ["trim", "upper"])
    cfg = {
        **temp_project_store.read_config(),
        "link_mode": "dedupe_only",
        "sources": [{"name": "main"}, {"name": "inc_delta", "incremental_delta": True}],
        "macros": [m_fn.model_dump()],
    }
    temp_project_store.write_config(cfg)
    with temp_project_store.get_sqlite_session() as sess:
        sess.add(Job(id="j_norm_dedupe_delta", kind="normalize", status="running"))
        sess.commit()

    # Act
    run_normalize_job(
        JobContext("j_norm_dedupe_delta", "normalize", {"source_name": "main"}, temp_project_store, threading.Event())
    )
    tbls_both = resolve_input_tables(con, cfg)
    rows_both = con.execute('SELECT unique_id, fn_clean FROM "_fuse_dedupe_all" ORDER BY unique_id').fetchall()

    con.execute("DROP VIEW IF EXISTS norm_inc_delta; DROP TABLE IF EXISTS norm_inc_delta;")
    tbls_mixed = resolve_input_tables(con, cfg)
    rows_mixed = con.execute('SELECT unique_id, fn_clean FROM "_fuse_dedupe_all" ORDER BY unique_id').fetchall()

    # Assert
    assert tbls_both == {"main": "_fuse_dedupe_all"}
    assert rows_both == [(1, "ALICE"), (2, "BOB")]
    assert tbls_mixed == {"main": "_fuse_dedupe_all"}
    assert rows_mixed == [(1, "ALICE"), (2, None)]


def test_sample_distinct_ratios_uses_full_relation_cardinality(
    norm_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore
) -> None:
    """Verify unprofiled >10k-row tables compute approx_count_distinct(col) / COUNT(*) over the full relation instead of 10k sample size."""
    norm_con.execute(
        "CREATE TABLE src_medcard AS SELECT range + 1 AS __row, concat('v_', range % 5000) AS code FROM range(100000)"
    )
    m_code = _macro("m_code", "CleanCode", "code", "code_clean", ["date_iso"])
    rcols_m, eff_m, rts_m = _resolve_norm_inputs(norm_con, "medcard", [m_code])
    sql_med = MacroCompiler.compile_table_materialization_sql(
        "medcard", eff_m, rcols_m, SynonymStore(temp_project_store), rts_m
    )
    assert 'CREATE OR REPLACE TEMP TABLE "__dict_' in sql_med


def test_streaming_pyarrow_batching_empty_table_and_nfkc_synonym_single_lookup(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify bounded chunked PyArrow streaming (incl. empty table), UAX #15 NFKC before synonym_replace, and single SynonymStore lookup per category."""
    import fused_engine.normalize as norm_mod

    monkeypatch.setattr(norm_mod, "_PYARROW_BATCH_SIZE", 2)
    st = SynonymStore(temp_project_store)
    st.create_synonym("compat_cat", "tm", "Trademark", scope="project")
    st.create_synonym("compat_cat", "no", "Number", scope="project")
    st.create_synonym("compat_cat", "ii", "Second", scope="project")
    st.create_synonym("compat_cat", "21", "TwentyOne", scope="project")

    calls = 0
    orig_get = st.get_canonical_mapping

    def _spy_get(cat: str) -> dict[str, str]:
        nonlocal calls
        calls += 1
        return orig_get(cat)

    monkeypatch.setattr(st, "get_canonical_mapping", _spy_get)
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE src_stream AS "
            "SELECT 1 AS __row, 'Acme \u2122' AS txt, '020 7946 0921' AS ph "
            "UNION ALL SELECT 2, '\u2116 5', '020 7946 0922' "
            "UNION ALL SELECT 3, 'Henry \u2161', '020 7946 0923' "
            "UNION ALL SELECT 4, 'file \u00b2\u2460', '020 7946 0924' "
            "UNION ALL SELECT 5, NULL, NULL"
        )
        m_syn = MacroDefinition(
            id="m_syn",
            name="Syn",
            input_column="txt",
            output_column="txt_syn",
            steps=[MacroStep(type="synonym_replace", params={"category": "compat_cat"})],
        )
        m_ph = MacroDefinition(
            id="m_ph",
            name="Ph",
            input_column="ph",
            output_column="ph_e164",
            steps=[MacroStep(type="phone_e164", params={"country": "GB"})],
        )
        materialize_table_macros(con, "stream", [m_syn, m_ph], ["__row", "txt", "ph"], st)
        rows = con.execute("SELECT txt_syn, ph_e164 FROM norm_stream ORDER BY __row").fetchall()
        assert rows == [
            ("Acme Trademark", "+442079460921"),
            ("Number 5", "+442079460922"),
            ("Henry Second", "+442079460923"),
            ("file TwentyOne", "+442079460924"),
            (None, None),
        ]
        assert calls == 1

        con.execute("CREATE TABLE src_empty (__row BIGINT, txt VARCHAR, ph VARCHAR);")
        materialize_table_macros(
            con,
            "empty",
            [m_syn, m_ph, _macro("m_dm", "DM", "txt", "txt_dm", ["double_metaphone"])],
            ["__row", "txt", "ph"],
            st,
        )
        assert con.execute("SELECT COUNT(*) FROM norm_empty").fetchone() == (0,)
        desc = {str(r[0]): str(r[1]) for r in con.execute("DESCRIBE norm_empty").fetchall()}
        assert desc["txt_dm"] == "VARCHAR[]"
    finally:
        con.close()


def test_normalize_streams_directly_to_parquet_view_and_drops_temp_dicts(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify materialize_source_norm streams directly via write_parquet_atomic without creating an in-memory BASE TABLE and drops __dict_* temp tables on success and error."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE VIEW src_direct AS SELECT 1 AS __row, '  Smith  ' AS sn, '\ufb01le' AS txt UNION ALL SELECT 2, '  Smyth  ', 'ok'"
    )
    macros = [
        _macro("m_sn_dm", "DM", "sn", "sn_dm", ["trim", "double_metaphone"]),
        _macro("m_txt_nf", "NF", "txt", "txt_nf", ["nfkc"]),
    ]

    seen_queries: list[str] = []
    orig_write = temp_project_store.write_parquet_atomic

    def _spy_write(query_sql: str, target_path: Any, *, con: Any = None, mount_view_as: str | None = None) -> int:
        seen_queries.append(query_sql)
        return orig_write(query_sql, target_path, con=con, mount_view_as=mount_view_as)

    monkeypatch.setattr(temp_project_store, "write_parquet_atomic", _spy_write)

    cnt = materialize_source_norm(temp_project_store, con, "direct", macros)

    assert cnt == 2
    assert len(seen_queries) == 1
    assert '"src_direct"' in seen_queries[0]
    assert '"norm_direct"' not in seen_queries[0]
    t_row = con.execute("SELECT table_type FROM information_schema.tables WHERE table_name = 'norm_direct'").fetchone()
    assert t_row == ("VIEW",)
    assert (temp_project_store.cache_dir / "norm_direct.parquet").is_file()
    assert con.execute("SELECT sn_dm, txt_nf FROM norm_direct ORDER BY __row").fetchall() == [
        (["SM0", "XMT"], "file"),
        (["SM0", "XMT"], "ok"),
    ]
    assert (
        con.execute(
            "SELECT table_name FROM information_schema.tables WHERE starts_with(table_name, '__dict_')"
        ).fetchall()
        == []
    )

    def _fail_write(*_args: Any, **_kwargs: Any) -> int:
        raise OSError("simulated stream write failure")

    monkeypatch.setattr(temp_project_store, "write_parquet_atomic", _fail_write)
    with pytest.raises(OSError, match="simulated stream write failure"):
        materialize_source_norm(temp_project_store, con, "direct", macros)
    assert (
        con.execute(
            "SELECT table_name FROM information_schema.tables WHERE starts_with(table_name, '__dict_')"
        ).fetchall()
        == []
    )


def test_normalize_in_memory_fallback_and_persist_roundtrip(temp_project_store: ProjectStore) -> None:
    """Verify in-memory store drops stale norm VIEW, _can_stream_norm_parquet duck-typing, streamed row count reuse, and persist_normalized_table."""
    macros = [_macro("m_im", "Lower", "fn", "fn_low", ["lower"])]
    with ProjectStore(":memory:", in_memory=True) as mem_store:
        mem_store.initialize_layout("InMemNorm")
        mcon = mem_store.get_duckdb_connection()
        mcon.execute("CREATE VIEW src_inmem AS SELECT 1 AS __row, 'ALICE' AS fn UNION ALL SELECT 2, 'BOB'")
        mcon.execute("CREATE VIEW norm_inmem AS SELECT 1 AS __row")
        assert materialize_source_norm(mem_store, mcon, "inmem", macros) == 2
        assert mcon.execute("SELECT fn_low FROM norm_inmem ORDER BY __row").fetchall() == [("alice",), ("bob",)]
        assert materialize_table_macros(mcon, "inmem", macros, ["__row", "fn"], store=None) is None

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_ret AS SELECT 1 AS __row, 'ADA' AS fn UNION ALL SELECT 2, 'BOB'")
    assert materialize_table_macros(con, "ret", macros, ["__row", "fn"], store=temp_project_store) == 2

    duck_store = SimpleNamespace(
        cache_dir=temp_project_store.cache_dir, write_parquet_atomic=lambda *_a, **_kw: "non_int"
    )
    assert materialize_table_macros(con, "ret", macros, ["__row", "fn"], store=duck_store) is None
    assert (
        materialize_table_macros(
            con,
            "ret",
            macros,
            ["__row", "fn"],
            target_table="norm_ret_mem_ns",
            store=SimpleNamespace(in_memory=True, write_parquet_atomic=lambda *_a, **_kw: 1),
        )
        is None
    )
    assert (
        materialize_table_macros(
            con,
            "ret",
            macros,
            ["__row", "fn"],
            target_table="norm_ret_nc_ns",
            store=SimpleNamespace(in_memory=False, write_parquet_atomic="not_callable"),
        )
        is None
    )

    con.execute("CREATE OR REPLACE VIEW src_stub_cnt AS SELECT 1 AS __row, 'ADA' AS fn")
    stub_cnt_store = SimpleNamespace(cache_dir=temp_project_store.cache_dir, write_parquet_atomic=lambda *_a, **_kw: 5)
    assert _exec_source_norm_sql(stub_cnt_store, con, "stub_cnt", macros, ["__row", "fn"]) == 5

    con.execute("CREATE TABLE src_persisted_ok AS SELECT 1 AS __row, 'ada' AS fn")
    _write_norm_parquet(temp_project_store, con, "persisted_ok", "SELECT __row, fn FROM src_persisted_ok")
    assert con.execute("SELECT __row, fn FROM norm_persisted_ok").fetchall() == [(1, "ada")]


def test_normalize_case_insensitive_overwrite_empty_replacement_flags_and_pyarrow_cancel(
    norm_con: duckdb.DuckDBPyConnection,
) -> None:
    """Verify T3-01 (Name -> name overwrite), T3-04 (replacement=''), P3-A3-01 (flags=''), and PA1-A3-03 (check_cancelled in PyArrow dict streaming)."""
    norm_con.execute("CREATE TABLE src_ci AS SELECT 1 AS __row, '  Ada  Lovelace  ' AS \"Name\", 'a-b-c' AS code")
    m_name = MacroDefinition(
        id="m_ci",
        name="NormName",
        input_column="Name",
        output_column="name",
        steps=[
            MacroStep(type="trim"),
            MacroStep(type="collapse_whitespace", params={"replacement": ""}),
            MacroStep(type="lower"),
        ],
    )
    m_rx = MacroDefinition(
        id="m_rx",
        name="FirstDashOnly",
        input_column="code",
        output_column="code",
        steps=[MacroStep(type="regex_replace", params={"pattern": "-", "replacement": "_", "flags": ""})],
    )
    materialize_table_macros(norm_con, "ci", [m_name, m_rx], ["__row", "Name", "code"])
    cols = [str(r[0]) for r in norm_con.execute("DESCRIBE norm_ci").fetchall()]
    assert cols == ["__row", "name", "code"]
    assert norm_con.execute("SELECT name, code FROM norm_ci").fetchall() == [("adalovelace", "a_b-c")]

    m_pa = MacroDefinition(
        id="m_pa", name="NFKC", input_column="Name", output_column="name_nfkc", steps=[MacroStep(type="nfkc")]
    )

    def _cancel_now() -> None:
        raise InterruptedError("cancelled in batch loop")

    with pytest.raises(InterruptedError, match="cancelled in batch loop"):
        materialize_table_macros(norm_con, "ci", [m_pa], ["__row", "Name", "code"], check_cancelled=_cancel_now)


def test_h04_m03_preview_ephemeral_duckdb_and_deterministic_fallback_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify H-04 preview_macro_transformations uses open_ephemeral_duckdb and M-03 deterministic fallback __row ordering."""
    import fused_engine.normalize as norm_mod
    from fused_engine.sqlutil import open_ephemeral_duckdb

    calls: list[int] = []

    def _spy_ephemeral() -> Any:
        calls.append(1)
        return open_ephemeral_duckdb()

    monkeypatch.setattr(norm_mod, "open_ephemeral_duckdb", _spy_ephemeral)
    m = _macro("m_prev", "TrimLower", "name", "name_clean", ["trim", "lower"])
    res = preview_macro_transformations(m, ["  Ada  ", None, "GRACE"], con=None)
    assert calls == [1]
    assert res.output_values == ["ada", None, "grace"]

    sql_with_cols = MacroCompiler.compile_table_materialization_sql("no_row_src", [m], ["name", "city"])
    assert 'row_number() OVER (ORDER BY "src"."name", "src"."city") AS "__row"' in sql_with_cols


def test_wave1_macro_registry_aliases_types_and_validation_guards() -> None:
    """Verify strip_dba_boilerplate, rare_token_idf, and org_simhash_128 registry, aliases, types, and guards."""
    assert {"strip_dba_boilerplate", "rare_token_idf", "org_simhash_128"} <= set(STEP_REGISTRY)
    for alias, canon in (
        ("strip_dba", "strip_dba_boilerplate"),
        ("dba_strip", "strip_dba_boilerplate"),
        ("idf_rare_tokens", "rare_token_idf"),
        ("b1_idf", "rare_token_idf"),
        ("simhash_128", "org_simhash_128"),
        ("s2_br", "org_simhash_128"),
    ):
        assert STEP_ALIASES[alias] == canon
        assert normalize_step_type(alias) == canon

    assert is_array_step("rare_token_idf") is True
    assert is_array_step("b1_idf") is True
    assert is_array_step("double_metaphone", {"return_mode": "secondary"}) is True
    assert is_array_step("double_metaphone", {"return_mode": "primary"}) is False
    assert is_array_step("org_simhash_128") is False
    assert is_array_step("strip_dba_boilerplate") is False

    empty_sql = MacroCompiler.compile(MacroDefinition(id="m_emp", name="E", input_column="org", output_column="org"))
    assert empty_sql == 'CAST("org" AS VARCHAR)'
    dba_sql = MacroCompiler.compile(_macro("m_dba", "DBA", "org", "org", ["strip_dba_boilerplate"]))
    rt_sql = MacroCompiler.compile(_macro("m_rt", "RT", "org", "org_rare_tokens", ["strip_dba", "lower", "b1_idf"]))
    sig_sql = MacroCompiler.compile(_macro("m_s2", "S2", "org", "org_s2br", ["dba_strip", "lower", "s2_br"]))
    assert dba_sql.endswith("AS VARCHAR)")
    assert rt_sql.endswith("AS VARCHAR[])")
    assert sig_sql.endswith("AS STRUCT(lo UBIGINT, hi UBIGINT))")

    non_interned_rt = "".join(["rare_token_", "idf"])
    with pytest.raises(ValueError, match=r"Array-producing step.*_rare_tokens") as rt_exc:
        MacroCompiler.compile(_macro("b1_rt", "B1", "org", "org", [non_interned_rt]))
    assert "return_mode" not in str(rt_exc.value)
    with pytest.raises(ValueError, match=r"Array-producing step.*_dmeta.*return_mode='primary'"):
        MacroCompiler.compile(_macro("b1_dm", "DM", "org", "org", ["double_metaphone"]))
    with pytest.raises(ValueError, match=r"Signature step.*_s2br") as s2_exc:
        MacroCompiler.compile(_macro("b2_s2", "S2", "org", "org", ["org_simhash_128"]))
    assert "Array-producing" not in str(s2_exc.value)

    for bad_macro, match in (
        (_macro("b1", "B1", "org", "org", ["rare_token_idf"]), "in-place"),
        (_macro("b2", "B2", "org", "org", ["org_simhash_128"]), "in-place"),
        (_macro("b3", "B3", "org", "org_rt", ["rare_token_idf", "lower"]), "after array-producing step"),
        (_macro("b4", "B4", "org", "org_s2", ["org_simhash_128", "lower"]), "after signature-producing step"),
        (_macro("b5", "B5", "org", "org_s2", ["double_metaphone", "org_simhash_128"]), "after array-producing step"),
        (_macro("b6", "B6", "org", "org_rt", ["org_simhash_128", "rare_token_idf"]), "after signature-producing step"),
    ):
        with pytest.raises(ValueError, match=match):
            MacroCompiler.compile(bad_macro)

    # Non-special steps ignore unrelated rare_token_idf/org_simhash_128 keys; non-interned step names still validate.
    validate_step("upper", {"min_df": 0, "seed": -1})
    validate_step("lower", {"seed": -1})
    with pytest.raises(ValueError, match="min_df"):
        validate_step("rare_token_idf", {"min_df": 0})
    with pytest.raises(ValueError, match="out of range"):
        validate_step("".join(["org_simhash_", "128"]), {"seed": -1})


def test_wave1_macros_end_to_end_materialize_preview_and_job(
    norm_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore
) -> None:
    """Verify strip_dba_boilerplate, rare_token_idf, and org_simhash_128 chain end-to-end in materialize, preview, and job."""
    norm_con.execute(
        """
        CREATE TABLE src_orgs_w1 AS
        SELECT * FROM (VALUES
            (1, 'AYALA LAND HOLDINGS CORP, DBA AYALA MALLS'),
            (2, 'HOLDINGS CORP AYALA LAND; TRADING AS MAKATI SHOP'),
            (3, 'MANILA ELECTRIC POWER CORP'),
            (4, NULL)
        ) AS t(__row, org_name)
        """
    )
    m_dba = _macro("m_dba", "DBA", "org_name", "org_clean", ["strip_dba_boilerplate", "lower"])
    m_rt = MacroDefinition(
        id="m_rt",
        name="RT",
        input_column="org_name",
        output_column="org_name_rare_tokens",
        steps=[
            MacroStep(type="strip_dba_boilerplate"),
            MacroStep(type="lower"),
            MacroStep(type="rare_token_idf", params={"min_df": 2, "max_df": 2, "top_k": 2}),
        ],
    )
    m_s2 = MacroDefinition(
        id="m_s2",
        name="S2",
        input_column="org_name",
        output_column="org_name_s2br",
        steps=[
            MacroStep(type="nfkc"),
            MacroStep(type="strip_dba_boilerplate"),
            MacroStep(type="lower"),
            MacroStep(type="org_simhash_128", params={"seed": 42}),
        ],
    )
    materialize_table_macros(norm_con, "orgs_w1", [m_dba, m_rt, m_s2], ["__row", "org_name"])

    desc = {str(r[0]): str(r[1]).upper() for r in norm_con.execute("DESCRIBE norm_orgs_w1").fetchall()}
    assert desc["org_name_s2br"] == "STRUCT(LO UBIGINT, HI UBIGINT)"
    assert desc["org_name_rare_tokens"] == "VARCHAR[]"
    rows = norm_con.execute(
        "SELECT __row, org_clean, org_name_rare_tokens, org_name_s2br FROM norm_orgs_w1 ORDER BY __row"
    ).fetchall()
    assert rows[0][1] == "ayala land holdings corp"
    assert rows[1][1] == "holdings corp ayala land"
    assert rows[0][2] == rows[1][2] == ["ayala", "holdings"]
    assert rows[0][3] is not None
    assert rows[0][3] == rows[1][3]
    assert rows[0][3] != rows[2][3]
    assert rows[3][1:] == (None, None, None)

    leftovers = norm_con.execute(
        "SELECT table_name FROM information_schema.tables "
        "WHERE starts_with(table_name, '__dict_') OR starts_with(table_name, '__rt_')"
    ).fetchall()
    assert leftovers == []

    # Preview all 3 macros (including pre-steps preserving raw input_values)
    samples: list[str | None] = [
        "AYALA LAND HOLDINGS CORP, DBA AYALA MALLS",
        "HOLDINGS CORP AYALA LAND; TRADING AS MAKATI SHOP",
        None,
    ]
    pv_dba = preview_macro_transformations(m_dba, samples, con=norm_con)
    pv_rt = preview_macro_transformations(m_rt, samples, con=norm_con)
    pv_s2 = preview_macro_transformations(m_s2, samples, con=norm_con)
    assert pv_dba.output_values == ["ayala land holdings corp", "holdings corp ayala land", None]
    assert pv_rt.output_values == ["['ayala', 'corp']", "['ayala', 'corp']", None]
    assert [r.input_value for r in pv_rt.rows] == samples
    assert pv_s2.input_values == samples
    assert [r.input_value for r in pv_s2.rows] == samples
    assert [r.output_value for r in pv_s2.rows] == pv_s2.output_values
    assert pv_s2.output_values[0] is not None
    assert pv_s2.output_values[0].startswith("s2br:")
    assert pv_s2.output_values[0] == pv_s2.output_values[1]
    assert (
        pv_s2.output_values[0]
        != preview_macro_transformations(m_s2, ["MANILA ELECTRIC POWER CORP"], con=norm_con).output_values[0]
    )
    assert pv_s2.output_values[2] is None


def test_wave1_macros_preview_raw_custom_and_job(
    norm_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore
) -> None:
    """Verify org_simhash_128 preview without/with custom_sql pre-steps and full normalize job persistence."""
    m_dba = _macro("m_dba", "DBA", "org_name", "org_clean", ["strip_dba_boilerplate", "lower"])
    m_rt = MacroDefinition(
        id="m_rt",
        name="RT",
        input_column="org_name",
        output_column="org_name_rare_tokens",
        steps=[
            MacroStep(type="strip_dba_boilerplate"),
            MacroStep(type="lower"),
            MacroStep(type="rare_token_idf", params={"min_df": 2, "max_df": 2, "top_k": 2}),
        ],
    )
    m_s2 = MacroDefinition(
        id="m_s2",
        name="S2",
        input_column="org_name",
        output_column="org_name_s2br",
        steps=[
            MacroStep(type="nfkc"),
            MacroStep(type="strip_dba_boilerplate"),
            MacroStep(type="lower"),
            MacroStep(type="org_simhash_128", params={"seed": 42}),
        ],
    )
    pv_s2_raw = preview_macro_transformations(
        MacroDefinition(
            id="m_s2_raw",
            name="S2Raw",
            input_column="org_name",
            output_column="org_name_s2br",
            steps=[MacroStep(type="org_simhash_128", params={"seed": 99})],
        ),
        ["AYALA LAND", None],
        con=norm_con,
    )
    pv_s2_custom = preview_macro_transformations(
        MacroDefinition(
            id="m_s2_cust",
            name="S2Cust",
            input_column="org_name",
            output_column="org_name_s2br",
            steps=[
                MacroStep(type="custom_sql", params={"sql_expression": "COALESCE({col}, 'FALLBACK')"}),
                MacroStep(type="org_simhash_128"),
            ],
        ),
        ["FALLBACK", None],
        con=norm_con,
    )
    assert pv_s2_raw.output_values[0] is not None
    assert pv_s2_raw.output_values[1] is None
    assert pv_s2_custom.output_values[0] is not None
    assert pv_s2_custom.output_values[0] == pv_s2_custom.output_values[1]
    pv_rt_custom = preview_macro_transformations(
        MacroDefinition(
            id="m_rt_cust",
            name="RTCust",
            input_column="org_name",
            output_column="org_name_rt",
            steps=[
                MacroStep(type="custom_sql", params={"sql_expression": "COALESCE({col}, 'Alpha Beta')"}),
                MacroStep(type="rare_token_idf", params={"min_df": 2, "max_df": 5, "top_k": 2}),
            ],
        ),
        ["Alpha Beta", None],
        con=norm_con,
    )
    assert pv_rt_custom.output_values == ["['alpha', 'beta']", "['alpha', 'beta']"]
    # SQL-only plan with org_simhash_128 + pre-step must not invoke PyArrow execution (cur is None).
    s2_sql_plan = MacroCompiler.compile_table_materialization_sql(
        "s2_sql_only",
        [_macro("m_s2_sq", "S2SQL", "org_name", "org_s2", ["trim", "org_simhash_128"])],
        ["id", "org_name"],
    )
    assert "__dict_s2br_" in s2_sql_plan

    # Full normalize job (Parquet persistence + _norm_one validation + cancellation cleanup)
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE VIEW src_w1_job AS "
        "SELECT 1 AS __row, 'AYALA LAND CORP DBA SHOP' AS org_name "
        "UNION ALL SELECT 2, 'CORP AYALA LAND T/A OTHER'"
    )
    jm = JobManager()
    try:
        jid = submit_normalize_job(jm, temp_project_store, "w1_job", [m_dba, m_rt, m_s2])
        assert jm.wait_for_store_idle(temp_project_store, timeout=15.0)
        with temp_project_store.get_sqlite_session() as s:
            jb = s.get(Job, jid)
            assert jb is not None
            assert jb.status == "done"
        jrows = con.execute(
            "SELECT org_clean, org_name_rare_tokens, org_name_s2br FROM norm_w1_job ORDER BY __row"
        ).fetchall()
        assert jrows[0][0] == "ayala land corp"
        assert jrows[0][1] == jrows[1][1] == ["ayala", "corp"]
        assert jrows[0][2] == jrows[1][2]
    finally:
        jm.shutdown()


def test_runner_row_clause_s2br_chain_pyarrow_presteps_and_progress(temp_project_store: ProjectStore) -> None:
    """Verify runner edge cases: __id vs __row, d_by->s2br chaining, PyArrow pre-steps, cancel hooks, and job progress."""
    bare_con = duckdb.connect(":memory:")
    try:
        # 1. Table with '__id' (< '__row') and no '__row' + rare_token_idf, and table WITH non-1-based '__row'.
        bare_con.execute(
            'CREATE TABLE "src_idcol" ("__id" BIGINT, "org_name" VARCHAR, "ph" VARCHAR, "extra" VARCHAR);'
            "INSERT INTO \"src_idcol\" VALUES (1, 'Alpha Pacific', '020 7946 0921', 'x'), "
            "(2, 'Pacific Alpha', '020 7946 0921', 'y'), (3, 'Solo', '020 7946 0922', 'z');"
        )
        m_rt = MacroDefinition(
            id="m_rt_id",
            name="RT",
            input_column="org_name",
            output_column="org_rt",
            steps=[MacroStep(type="rare_token_idf", params={"min_df": 2, "max_df": 2, "top_k": 2})],
        )
        m_ph_rt = MacroDefinition(
            id="m_ph_rt",
            name="PhRT",
            input_column="ph",
            output_column="ph_rt",
            steps=[
                MacroStep(type="phone_e164", params={"country": "GB"}),
                MacroStep(type="rare_token_idf", params={"min_df": 2, "max_df": 2, "top_k": 1}),
            ],
        )
        m_ph_s2 = MacroDefinition(
            id="m_ph_s2",
            name="PhS2",
            input_column="ph",
            output_column="ph_s2",
            steps=[MacroStep(type="phone_e164", params={"country": "GB"}), MacroStep(type="org_simhash_128")],
        )
        m_low = _macro("m_low_d", "Low", "org_name", "org_low", ["lower"])
        m_s2_direct = _macro("m_s2_dir", "S2Dir", "org_low", "org_s2_dir", ["org_simhash_128"])
        m_s2_chain = _macro("m_s2_ch", "S2Ch", "org_low", "org_s2", ["trim", "org_simhash_128"])
        m_s2_mc = MacroDefinition(
            id="m_s2_mc",
            name="S2MC",
            input_column="org_low",
            output_column="org_s2_mc",
            steps=[
                MacroStep(type="custom_sql", params={"sql_expression": "{col} || ' ' || src.extra"}),
                MacroStep(type="org_simhash_128"),
            ],
        )
        materialize_table_macros(
            bare_con,
            "idcol",
            [m_rt, m_ph_rt, m_ph_s2, m_low, m_s2_direct, m_s2_chain, m_s2_mc],
            ["__id", "org_name", "ph", "extra"],
            rts={"org_name": 0.1},
        )
        rows = bare_con.execute(
            'SELECT "__id", org_rt, ph_rt, ph_s2, org_s2_dir, org_s2, org_s2_mc FROM norm_idcol ORDER BY "__id"'
        ).fetchall()
        assert rows[0][1] == rows[1][1] == ["alpha", "pacific"]
        assert rows[0][2] == rows[1][2] == ["442079460921"]
        assert rows[2][2] == []
        assert rows[0][3] == rows[1][3]
        assert rows[0][3] != rows[2][3]
        assert rows[0][4] == rows[1][4] == rows[0][5]
        assert rows[0][6] != rows[1][6]

        bare_con.execute(
            'CREATE TABLE "src_hasrow" ("__row" BIGINT, "org_name" VARCHAR);'
            "INSERT INTO \"src_hasrow\" VALUES (20, 'Alpha Beta'), (10, 'Beta Alpha');"
        )
        materialize_table_macros(bare_con, "hasrow", [m_rt], ["__row", "org_name"])
        assert [r[0] for r in bare_con.execute('SELECT "__row" FROM norm_hasrow ORDER BY "__row"').fetchall()] == [
            10,
            20,
        ]

        def _cancel() -> None:
            raise InterruptedError("stop s2br")

        with pytest.raises(InterruptedError, match="stop s2br"):
            materialize_table_macros(
                bare_con, "idcol", [m_s2_chain], ["__id", "org_name", "ph", "extra"], check_cancelled=_cancel
            )
    finally:
        bare_con.close()


def test_runner_multisource_progress_and_dedupe_isolation(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify multi-source job progress units (i * 3) and dedupe_only rare-token corpus isolation."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE VIEW src_ds1 AS SELECT 1 AS __row, 'UniqueLeft Shared' AS org_name; "
        "CREATE OR REPLACE VIEW src_ds2 AS SELECT 1 AS __row, 'UniqueLeft Other' AS org_name;"
    )
    m_rt_dedupe = MacroDefinition(
        id="m_rt_d",
        name="RT",
        input_column="org_name",
        output_column="org_rt",
        steps=[MacroStep(type="rare_token_idf", params={"min_df": 2, "max_df": 10, "top_k": 2})],
    )
    cfg = temp_project_store.read_config()
    cfg["link_mode"] = "dedupe_only"
    cfg["sources"] = [{"name": "ds1"}, {"name": "ds2"}]
    cfg["macros"] = [m_rt_dedupe.model_dump()]
    temp_project_store.write_config(cfg)
    with temp_project_store.uow() as sess:
        sess.add(Job(id="j_prog", kind="normalize", status="running"))

    progress_seq: list[tuple[int, int]] = []
    ctx = JobContext("j_prog", "normalize", {}, temp_project_store, threading.Event())
    orig_rep = ctx.report_progress

    def _spy_progress(units_done: int, units_total: int, **kw: Any) -> None:
        progress_seq.append((units_done, units_total))
        orig_rep(units_done=units_done, units_total=units_total, **kw)

    monkeypatch.setattr(ctx, "report_progress", _spy_progress)
    run_normalize_job(ctx)
    assert progress_seq == [(1, 6), (2, 6), (3, 6), (4, 6), (5, 6), (6, 6)]
    # In dedupe_only mode, 'uniqueleft' has df=1 in ds1 and df=1 in ds2, so it must NOT leak across sources.
    assert con.execute("SELECT org_rt FROM norm_ds1").fetchone() == ([],)
    assert con.execute("SELECT org_rt FROM norm_ds2").fetchone() == ([],)


def test_compiler_trim_sides_null_if_variants_and_step_defaults(norm_con: duckdb.DuckDBPyConnection) -> None:
    """Verify _as_varchar reuse, trim sides/characters, null_if list/empty variants, and substring/regex_extract/phone defaults."""
    assert norm_compiler._as_varchar("CAST(col AS VARCHAR)") == "CAST(col AS VARCHAR)"
    assert norm_compiler._as_varchar("CAST(col AS INT)") == "CAST(CAST(col AS INT) AS VARCHAR)"

    trim_cases = (
        ("leading", "xy", "helloxy"),
        ("left", "xy", "helloxy"),
        ("l", "xy", "helloxy"),
        ("trailing", "xy", "xyhello"),
        ("right", "xy", "xyhello"),
        ("r", "xy", "xyhello"),
        ("both", "xy", "hello"),
    )
    for side, chars, expected in trim_cases:
        expr, _ = MacroCompiler._compile_step("trim", "'xyhelloxy'", {"side": side, "characters": chars})
        assert norm_con.execute(f"SELECT {expr}").fetchone() == (expected,)

    for params, inp, exp_val in (
        ({"values": ["N/A", "NONE"]}, "'NONE'", None),
        ({"values": ("keep",)}, "'keep'", None),
        ({"values": []}, "''", ""),
        ({"values": "".join([])}, "''", None),
    ):
        ni_expr, _ = MacroCompiler._compile_step("null_if", inp, params)
        assert norm_con.execute(f"SELECT {ni_expr}").fetchone() == (exp_val,)

    re_idx_expr, _ = MacroCompiler._compile_step(
        "regex_extract", "'id-123'", {"pattern": r"id-(\d+)", "group_index": 1}
    )
    assert norm_con.execute(f"SELECT {re_idx_expr}").fetchone() == ("123",)

    cs_expr, _ = MacroCompiler._compile_step("custom_sql", "'hi'", {"expression": "UPPER({})"})
    assert norm_con.execute(f"SELECT {cs_expr}").fetchone() == ("HI",)
    cs_def, _ = MacroCompiler._compile_step("custom_sql", "'hi'", {})
    assert norm_con.execute(f"SELECT {cs_def}").fetchone() == ("hi",)

    ph_expr, _ = MacroCompiler._compile_step("phone_e164", "'col'", {"country": None})
    assert ph_expr == "fuse_phone_e164(CAST(CAST('col' AS VARCHAR) AS VARCHAR), '')"

    long_val = "'" + ("a" * 105) + "'"
    sub_def, _ = MacroCompiler._compile_step("substring", long_val, {})
    assert norm_con.execute(f"SELECT {sub_def}").fetchone() == ("a" * 100,)
    sub_len, _ = MacroCompiler._compile_step("substring", "'abcdef'", {"length": 3})
    assert norm_con.execute(f"SELECT {sub_len}").fetchone() == ("abc",)


def test_validate_step_type_and_bounds_isolation() -> None:
    """Verify validate_step checks collections, enums, and bounds only for their owning step types."""
    for bad_step, bad_params in (
        ("null_if", {"values": 123}),
        ("synonym_replace", {"mapping": ["a"]}),
        ("date_iso", {"formats": "2020-01-01"}),
        ("date_iso", {"formats": [123]}),
    ):
        with pytest.raises(TypeError):
            validate_step(bad_step, bad_params)

    validate_step("date_iso", {"values": 123, "mapping": ["a"]})
    validate_step("null_if", {"formats": 123, "mapping": ["a"]})
    validate_step("synonym_replace", {"formats": 123, "values": 123})
    validate_step("upper", {"formats": 123, "values": 123, "mapping": ["a"], "start": 0, "length": -1, "group": -1})

    validate_step("trim", {"side": "left", "return_mode": "bad"})
    validate_step("double_metaphone", {"side": "bad", "return_mode": "primary"})
    validate_step("regex_extract", {"group": 0, "group_index": 0})
    validate_step("substring", {"start": 1, "length": 0})
    validate_step("custom_sql", {"expression": "UPPER({})"})

    for bad_s, bad_p in (
        ("regex_extract", {"group_index": -1}),
        ("regex_extract", {"group": True}),
        ("substring", {"start": 0}),
        ("substring", {"length": -1}),
        ("substring", {"start": True}),
        ("custom_sql", {"expression": "   "}),
    ):
        with pytest.raises(ValueError, match=r".+"):
            validate_step(bad_s, bad_p)


def test_compiler_pushdown_ast_deps_synonyms_and_kwargs(
    norm_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore
) -> None:
    """Verify _has_non_spillable_or_heavy_op, _only_raw_val_col, rt=0.25 boundary, topo deps, _resolve_macro_synonyms, and kwargs."""
    m_dis_heavy = MacroDefinition(
        id="mdh",
        name="DH",
        input_column="c",
        output_column="c2",
        steps=[MacroStep(type="double_metaphone", enabled=False)],
    )
    assert _has_non_spillable_or_heavy_op(m_dis_heavy, "LOWER(c)") is False
    assert _has_non_spillable_or_heavy_op(m_dis_heavy, "(((") is False

    m_dis_cs = MacroDefinition(
        id="mdcs",
        name="DCS",
        input_column="c",
        output_column="c2",
        steps=[MacroStep(type="custom_sql", params={"sql_expression": "UPPER(other_col)"}, enabled=False)],
    )
    assert norm_compiler._only_raw_val_col(m_dis_cs) is True
    assert norm_compiler._has_custom_sql_step(m_dis_cs) is False
    assert (
        norm_compiler._only_raw_val_col(
            MacroDefinition(
                id="me",
                name="E",
                input_column="c",
                output_column="c2",
                steps=[MacroStep(type="custom_sql", params={"expression": "UPPER({})"})],
            )
        )
        is True
    )
    assert (
        norm_compiler._only_raw_val_col(
            MacroDefinition(
                id="mq",
                name="Q",
                input_column="c",
                output_column="c2",
                steps=[MacroStep(type="custom_sql", params={"expression": "UPPER(src.__raw_val)"})],
            )
        )
        is False
    )
    assert (
        norm_compiler._only_raw_val_col(
            MacroDefinition(
                id="mbad",
                name="B",
                input_column="c",
                output_column="c2",
                steps=[MacroStep(type="custom_sql", params={"expression": "((("})],
            )
        )
        is False
    )

    m_low = _macro("m_l", "L", "c", "c_l", ["lower"])
    assert "__dict_" not in MacroCompiler.compile_table_materialization_sql(
        "t", [m_low], ["__row", "c"], distinct_ratios={"c": 0.25}
    )
    assert "__dict_" in MacroCompiler.compile_table_materialization_sql(
        "t", [m_low], ["__row", "c"], distinct_ratios={"c": 0.24}
    )
    m_sib = MacroDefinition(
        id="msib",
        name="S",
        input_column="c",
        output_column="cs",
        steps=[MacroStep(type="custom_sql", params={"sql_expression": "CONCAT({col}, other)"})],
    )
    assert "__dict_" not in MacroCompiler.compile_table_materialization_sql(
        "t", [m_sib], ["__row", "c", "other"], distinct_ratios={"c": 0.05}
    )

    single = [m_low]
    assert MacroCompiler.sort_macros_topologically([]) == []
    assert MacroCompiler.sort_macros_topologically(single) is single
    m_cons = _macro("m_cons", "Cons", "b", "c", ["lower"])
    m_prod = _macro("m_prod", "Prod", "a", "b", ["trim"])
    m_inp = _macro("m_inp", "Inp", "b", "b", ["upper"])
    assert [m.id for m in MacroCompiler.sort_macros_topologically([m_cons, m_prod, m_inp])] == [
        "m_prod",
        "m_inp",
        "m_cons",
    ]

    st = SynonymStore(temp_project_store)
    st.create_synonym("cat1", "corp", "Corporation", scope="project")
    m_syn_dis = MacroDefinition(
        id="msd",
        name="SD",
        input_column="c",
        output_column="c2",
        steps=[MacroStep(type="synonym_replace", params={"category": "cat1"}, enabled=False)],
    )
    m_syn_empty_cat = MacroDefinition(
        id="msec",
        name="SEC",
        input_column="c",
        output_column="c2",
        steps=[MacroStep(type="synonym_replace", params={"category": ""})],
    )
    assert norm_compiler._resolve_macro_synonyms(m_syn_dis, st, {}) is m_syn_dis
    assert norm_compiler._resolve_macro_synonyms(m_syn_empty_cat, st, {}) is m_syn_empty_cat
    assert norm_compiler._resolve_macro_synonyms(m_low, st, {}) is m_low

    sql_kw = MacroCompiler.compile_table_materialization_sql(
        "t",
        [
            MacroDefinition(
                id="msyn",
                name="S",
                input_column="c",
                output_column="c2",
                steps=[MacroStep(type="synonym_replace", params={"category": "cat1"})],
            )
        ],
        ["__row", "c"],
        synonym_store=st,
        distinct_ratios={"c": 0.1},
    )
    assert "Corporation" in sql_kw


def test_pyarrow_exec_batch_boundaries_custom_sql_and_chained_d_by(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify PyArrow non-null batch boundary, non-empty sql_run pre-step, custom_sql null preservation, and chained d_by."""
    import fused_engine.normalize as norm_mod

    monkeypatch.setattr(norm_mod, "_PYARROW_BATCH_SIZE", 2)
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE src_pa2 AS "
            "SELECT 1 AS __row, '020-7946-0921' AS ph, '  hello  ' AS txt, 'US' AS cc "
            "UNION ALL SELECT 2, '020-7946-0922', 'world', 'US' "
            "UNION ALL SELECT 3, '020-7946-0923', NULL, 'GB'"
        )
        m_pre_sql = MacroDefinition(
            id="m_ps",
            name="PS",
            input_column="ph",
            output_column="ph_e164",
            steps=[
                MacroStep(type="regex_replace", params={"pattern": "-", "replacement": " "}),
                MacroStep(type="phone_e164", params={"country": "GB"}),
            ],
        )
        m_cust_null = MacroDefinition(
            id="m_cn",
            name="CN",
            input_column="txt",
            output_column="txt_cn",
            steps=[
                MacroStep(type="nfkc"),
                MacroStep(type="custom_sql", params={"sql_expression": "COALESCE({col}, 'MISSING')"}),
            ],
        )
        m_nf = _macro("m_nf", "NF", "txt", "txt_nf", ["nfkc"])
        m_low = _macro("m_lw", "LW", "txt_nf", "txt_low", ["lower"])
        m_syn = MacroDefinition(
            id="m_sy",
            name="SY",
            input_column="txt_low",
            output_column="txt_syn",
            steps=[MacroStep(type="synonym_replace", params={"mapping": {"hello": "hi"}}), MacroStep(type="upper")],
        )
        m_nomap = MacroDefinition(
            id="m_nm",
            name="NM",
            input_column="txt_low",
            output_column="txt_nm",
            steps=[MacroStep(type="synonym_replace", params={})],
        )
        materialize_table_macros(
            con, "pa2", [m_pre_sql, m_cust_null, m_nf, m_low, m_syn, m_nomap], ["__row", "ph", "txt", "cc"]
        )
        rows = con.execute("SELECT ph_e164, txt_cn, txt_syn, txt_nm FROM norm_pa2 ORDER BY __row").fetchall()
        assert rows == [
            ("+442079460921", "hello", "HI", "hello"),
            ("+442079460922", "world", "WORLD", "world"),
            ("+442079460923", "MISSING", None, None),
        ]

        class _ErrCur:
            def execute(self, *_a: Any) -> Any:
                raise RuntimeError("boom")

        assert norm_pa._has_duckdb_fn(_ErrCur(), "soundex") is False
        assert {"soundex", "double_metaphone"} <= norm_pa._pyarrow_ops_for_cursor(_ErrCur())
    finally:
        con.close()


def test_runner_preview_distinct_ratios_in_memory_and_target_resolution(
    norm_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify list preview formatting, SQL-only s2br/pyarrow plans, __ROW casing, _sample_distinct_ratios, and target resolution."""
    pv_dm = preview_macro_transformations(
        _macro("m_dm", "DM", "sn", "sn_dm", ["double_metaphone"]), ["Smith", None], con=norm_con
    )
    assert pv_dm.output_values == ["['SM0', 'XMT']", None]

    m_s2_dis = MacroDefinition(
        id="m_s2d",
        name="S2D",
        input_column="org",
        output_column="org_s2",
        steps=[MacroStep(type="lower", enabled=False), MacroStep(type="org_simhash_128")],
    )
    assert preview_macro_transformations(m_s2_dis, ["Acme"], con=norm_con).output_values[0] is not None

    m_dis_step = MacroDefinition(
        id="m_ds",
        name="DS",
        input_column="v",
        output_column="vo",
        steps=[MacroStep(type="upper", enabled=False), MacroStep(type="lower")],
    )
    assert preview_macro_transformations(m_dis_step, ["AbC"], con=norm_con).output_values == ["abc"]

    assert "__dict_s2br_" in MacroCompiler.compile_table_materialization_sql(
        "s2_pa", [_macro("ms2p", "S2P", "org", "org_s2", ["nfkc", "org_simhash_128"])], ["id", "org"]
    )
    assert "norm_pa_sql" in MacroCompiler.compile_table_materialization_sql(
        "pa_sql", [_macro("mps", "PS", "org", "org_nf", ["nfkc"])], ["__ROW", "org"]
    )
    sql_upper_row = MacroCompiler.compile_table_materialization_sql(
        "ur", [_macro("mu", "U", "org", "org_u", ["upper"])], ["__ROW", "org"]
    )
    assert "row_number()" not in sql_upper_row

    norm_con.execute("CREATE TABLE src_rat_empty (c1 VARCHAR, c2 VARCHAR);")
    assert norm_runner._sample_distinct_ratios(norm_con, '"src_rat_empty"', ["c1", "c2"]) == {}
    norm_con.execute(
        "CREATE TABLE src_rat (c1 VARCHAR, c2 VARCHAR); "
        "INSERT INTO src_rat VALUES ('a','1'),('a','2'),('a','3'),('a','4');"
    )
    assert norm_runner._sample_distinct_ratios(norm_con, '"src_rat"', ["c1", "c2"]) == {"c1": 0.25, "c2": 1.0}

    norm_con.execute(
        "CREATE TABLE src_prof_t (__row BIGINT, name VARCHAR); CREATE TABLE profile_prof_t (column_name VARCHAR, distinct_count BIGINT, total_count BIGINT); INSERT INTO profile_prof_t VALUES ('name', 0, 0), ('name', 1, 2);"
    )
    _, eff_p, rts_p = _resolve_norm_inputs(norm_con, "prof_t", [])
    assert eff_p == []
    assert rts_p == {"name": 0.5}

    st = temp_project_store
    tf_marker = st.cache_dir / "tf_keep.parquet"
    tf_marker.write_bytes(b"keep")
    with ProjectStore(":memory:", in_memory=True) as mem_st:
        mem_st.initialize_layout("InMem")
        mcon = mem_st.get_duckdb_connection()
        mcon.execute("CREATE VIEW src_z AS SELECT 1 AS __row, 'a' AS v WHERE 1=0")
        assert _exec_source_norm_sql(None, mcon, "z", [_macro("mz", "Z", "v", "vo", ["lower"])], ["__row", "v"]) == 0
        assert _exec_source_norm_sql(mem_st, mcon, "z", [], ["__row", "v"]) == 0
    assert tf_marker.exists()

    cfg_1 = {"link_mode": "link_only", "sources": [{"name": "s1"}, {"name": "s2"}]}
    assert norm_runner._resolve_normalize_targets("s1", cfg_1) == ["s1", "s2"]
    assert norm_runner._resolve_normalize_targets(
        "other", {"link_mode": "dedupe_only", "sources": [{"name": "s1"}, {"name": "s2"}]}
    ) == ["other"]
    assert norm_runner._resolve_normalize_targets(
        "inc", {"link_mode": "dedupe_only", "sources": [{"name": "main"}, {"name": "inc", "incremental_delta": True}]}
    ) == ["main", "inc"]


def test_runner_norm_one_errors_resume_progress_and_stage_done(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify _norm_one missing-source error, checkpoint duration_ms/kwargs, resumed progress units, and stage invalidation."""
    st = temp_project_store
    con = st.get_duckdb_connection()
    with st.uow() as s:
        s.add(Job(id="j_norm_err", kind="normalize", status="running"))
    ctx_err = JobContext("j_norm_err", "normalize", {}, st, threading.Event())
    with pytest.raises(RuntimeError, match="Failed to query source view/table 'src_missing_src'"):
        _norm_one(ctx_err, con, "missing_src", [], None, 0, 3)

    con.execute(
        "CREATE OR REPLACE VIEW src_s1 AS SELECT 1 AS __row, '  Ada  ' AS fn; "
        "CREATE OR REPLACE VIEW src_s2 AS SELECT 1 AS __row, '  Bob  ' AS fn; "
        "CREATE OR REPLACE TABLE norm_s2 AS SELECT 1 AS __row, 'Bob' AS fn;"
    )
    with st.uow() as s:
        s.add(Job(id="j_norm_cp2", kind="normalize", status="running"))
    ctx_cp = JobContext("j_norm_cp2", "normalize", {}, st, threading.Event())
    ctx_cp.record_checkpoint("materialize", "s2", output_path="norm_s2", row_count=1, duration_ms=1, status="done")

    prog_calls: list[tuple[int, int, dict[str, Any]]] = []
    orig_rep = ctx_cp.report_progress
    orig_rec = ctx_cp.record_checkpoint
    clock = [10.0]
    monkeypatch.setattr("fused_engine.normalize.runner.time.monotonic", lambda: clock[0])

    def _spy_rec(step: str, chunk_key: str, **kw: Any) -> None:
        clock[0] += 0.05
        orig_rec(step, chunk_key, **kw)

    def _spy_rep(units_done: int, units_total: int, **kw: Any) -> None:
        prog_calls.append((units_done, units_total, dict(kw)))
        orig_rep(units_done=units_done, units_total=units_total, **kw)

    monkeypatch.setattr(ctx_cp, "record_checkpoint", _spy_rec)
    monkeypatch.setattr(ctx_cp, "report_progress", _spy_rep)
    assert _norm_one(ctx_cp, con, "s2", [_macro("ms2", "S2", "fn", "fn", ["trim"])], None, 3, 6) == 1
    assert prog_calls == [(4, 6, {}), (5, 6, {}), (6, 6, {"rows_out": 1})]

    with st.get_sqlite_session() as sess:
        cp_rows = sess.query(JobCheckpoint).filter_by(job_id="j_norm_cp2").all()
        assert all(r.duration_ms >= 1 for r in cp_rows)

    st.write_config(
        {**st.read_config(), "link_mode": "link_only", "sources": [{"name": "s1"}, {"name": "s2"}], "macros": []}
    )
    stage_calls: list[tuple[str, bool, str]] = []
    orig_mark = st.mark_stage_done

    def _spy_stage(stage: Any, *, invalidate_downstream: bool = False, reason: str = "") -> None:
        stage_calls.append((str(stage), invalidate_downstream, reason))
        orig_mark(stage, invalidate_downstream=invalidate_downstream, reason=reason)

    monkeypatch.setattr(st, "mark_stage_done", _spy_stage)
    with st.uow() as s:
        s.add(Job(id="j_norm_done", kind="normalize", status="running"))
    run_normalize_job(JobContext("j_norm_done", "normalize", {"source_name": "s1"}, st, threading.Event()))
    assert stage_calls == [("normalize", True, "Normalized s1, s2 materialized (2 rows)")]
    assert con.execute("SELECT COUNT(*) FROM norm_s1").fetchone() == (1,)

    con.execute(
        "CREATE OR REPLACE VIEW src_only_a AS SELECT 1 AS __row, 'Quartz Solo' AS org; "
        "DROP VIEW IF EXISTS src_s2; DROP TABLE IF EXISTS src_s2;"
    )
    st.write_config({**st.read_config(), "link_mode": "link_only", "sources": [{"name": "only_a"}, {"name": "s2"}]})
    m_rt_one = MacroDefinition(
        id="m_rt1",
        name="RT1",
        input_column="org",
        output_column="org_rt",
        steps=[MacroStep(type="rare_token_idf", params={"min_df": 2, "max_df": 10, "top_k": 2})],
    )
    assert materialize_source_norm(st, con, "only_a", [m_rt_one]) == 1
    assert con.execute("SELECT org_rt FROM norm_only_a").fetchone() == (["quartz", "solo"],)


def test_compiler_batch_const_validation_ast_and_synonym_edges(
    norm_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore
) -> None:
    """Verify compiler constant, step validation bounds, AST checks, distinct pushdown, and non-interned custom_sql."""
    assert norm_compiler._PYARROW_BATCH_SIZE == 65_536
    validate_step("custom_sql", {"formats": "bad"})
    validate_step("lower", {"group": -1, "start": 0, "length": -1})
    validate_step("upper", {"sql_expression": "   "})
    validate_step("collapse_whitespace", {"sql_expression": "   "})
    non_interned_cs = "".join(["custom", "_sql"])
    with pytest.raises(ValueError, match="non-empty"):
        validate_step(non_interned_cs, {"sql_expression": "   "})
    with pytest.raises(ValueError, match="non-empty"):
        validate_step("custom_sql", {"sql_expression": 123})

    empty_ms: list[MacroDefinition] = []
    assert MacroCompiler.sort_macros_topologically(empty_ms) is empty_ms

    m_low = _macro("m_l", "L", "c", "c_l", ["lower"])
    assert norm_compiler._can_pushdown_distinct(m_low, 'LOWER("__raw_val")', 0.25) is False
    assert norm_compiler._has_non_spillable_or_heavy_op(m_low, "array_transform(x, y -> y)") is True
    assert norm_compiler._has_non_spillable_or_heavy_op(m_low, "UPPER(list)") is False

    m_upper_a = MacroDefinition(
        id="mua",
        name="UA",
        input_column="c",
        output_column="c2",
        steps=[MacroStep(type="custom_sql", params={"sql_expression": "UPPER(A)"})],
    )
    assert norm_compiler._only_raw_val_col(m_upper_a) is False

    cs_expr, _ = MacroCompiler._compile_step(non_interned_cs, "123", {"sql_expression": "{col} + 1"})
    assert norm_con.execute(f"SELECT {cs_expr}").fetchone() == (124,)

    st = SynonymStore(temp_project_store)
    st.create_synonym("cat_e", "corp", "Corporation", scope="project")
    for step_t in ("lower", "upper"):
        step_sql, _ = MacroCompiler._compile_step(step_t, "col_a", {"category": "cat_e"}, synonym_store=st)
        assert "Corporation" not in step_sql
    non_interned_syn = "".join(["synonym", "_replace"])
    syn_sql, _ = MacroCompiler._compile_step(non_interned_syn, "col_a", {"category": "cat_e"}, synonym_store=st)
    assert "Corporation" in syn_sql


def test_compiler_duck_enabled_deps_synonyms_and_positional_args(temp_project_store: ProjectStore) -> None:
    """Verify duck-typed steps without .enabled, _build_macro_deps alt index, synonym resolution, and positional args."""
    duck_dm: Any = SimpleNamespace(
        id="m_ddm",
        name="DDM",
        input_column="a",
        output_column="b",
        steps=[SimpleNamespace(type="double_metaphone", params={})],
    )
    duck_bad: Any = SimpleNamespace(
        id="m_dbad",
        name="DBad",
        input_column="a",
        output_column="b",
        steps=[SimpleNamespace(type="nonexistent_step", params={})],
    )
    assert norm_compiler._has_non_spillable_or_heavy_op(duck_dm, "LOWER(a)") is True
    assert norm_compiler._validate_macro_steps(duck_dm) is True
    assert norm_compiler._validate_macro_steps(_macro("m_lw", "LW", "a", "b", ["lower"])) is False
    with pytest.raises(ValueError, match="Unknown macro step"):
        norm_compiler._validate_macro_steps(duck_bad)
    assert "double_metaphone" in MacroCompiler.compile(duck_dm)

    non_interned_cs = "".join(["custom", "_sql"])
    for stp, exp_only, exp_cs in (
        (MacroStep(type="collapse_whitespace", params={"sql_expression": "other"}), True, False),
        (MacroStep(type="upper", params={"sql_expression": "other"}), True, False),
        (MacroStep(type=non_interned_cs, params={"sql_expression": "other"}), False, True),
        (SimpleNamespace(type="custom_sql", params={"sql_expression": "other"}), False, True),
    ):
        dm: Any = SimpleNamespace(id="m_x", name="X", input_column="a", output_column="b", steps=[stp])
        assert norm_compiler._only_raw_val_col(dm) is exp_only
        assert norm_compiler._has_custom_sql_step(dm) is exp_cs

    m_cons = _macro("m_cons", "Cons", "b", "c", ["lower"])
    m_prod = _macro("m_prod", "Prod", "a", "b", ["trim"])
    m_inp = _macro("m_inp", "Inp", "b", "b", ["upper"])
    assert norm_compiler._build_macro_deps([m_cons, m_prod, m_inp])[0] == [2]

    st = SynonymStore(temp_project_store)
    st.create_synonym("cat_d", "corp", "Corporation", scope="project")
    duck_syn: Any = SimpleNamespace(
        id="m_dsyn",
        name="DSyn",
        input_column="c",
        output_column="c2",
        steps=[
            SimpleNamespace(
                type="synonym_replace",
                params={"category": "cat_d"},
                model_copy=lambda *, update: SimpleNamespace(type="synonym_replace", **update),
            )
        ],
        model_copy=lambda *, update: SimpleNamespace(steps=update["steps"]),
    )
    res_duck = norm_compiler._resolve_macro_synonyms(duck_syn, st, {})
    assert res_duck.steps[0].params["mapping"] == {"corp": "Corporation"}
    for st_name in ("lower", "upper"):
        m_other = MacroDefinition(
            id="mo",
            name="O",
            input_column="c",
            output_column="c2",
            steps=[MacroStep(type=st_name, params={"category": "cat_d"})],
        )
        assert norm_compiler._resolve_macro_synonyms(m_other, st, {}) is m_other

    non_interned_syn = "".join(["synonym", "_replace"])
    m_syn_ni = MacroDefinition(
        id="msni",
        name="SNI",
        input_column="c",
        output_column="c2",
        steps=[MacroStep(type=non_interned_syn, params={"category": "cat_d"})],
    )
    assert norm_compiler._resolve_macro_synonyms(m_syn_ni, st, {}).steps[0].params["mapping"] == {"corp": "Corporation"}

    sql_pos2 = MacroCompiler.compile_table_materialization_sql("t", [m_syn_ni], ["__row", "c"], st, {"c": 0.9})
    sql_pos1 = MacroCompiler.compile_table_materialization_sql("t", [m_syn_ni], ["__row", "c"], st)
    assert "Corporation" in sql_pos2
    assert "Corporation" in sql_pos1


def test_pyarrow_exec_batch_bounds_mask_nulls_and_chained_d_by(
    norm_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify PyArrow step gating, keyword args, empty step plan, pre-SQL run, and chained d_by propagation."""
    import pyarrow as pa

    assert (
        norm_pa._step_needs_pyarrow(MacroStep(type="synonym_replace", params={}), frozenset({"synonym_replace"}))
        is False
    )
    non_interned_syn = "".join(["synonym", "_replace"])
    assert (
        norm_pa._step_needs_pyarrow(
            MacroStep(type=non_interned_syn, params={"mapping": {"a": "b"}}), frozenset({"synonym_replace"})
        )
        is True
    )
    duck_pa: Any = SimpleNamespace(
        id="m_dpa", name="DPA", input_column="v", output_column="vo", steps=[SimpleNamespace(type="nfkc", params={})]
    )
    assert norm_pa._macro_needs_pyarrow(duck_pa, frozenset({"nfkc"})) is True
    assert len(norm_pa._split_macro_segments(duck_pa)) == 1

    sib_step = MacroStep(type="".join(["custom", "_sql"]), params={"sql_expression": "CONCAT({col}, other)"})
    assert norm_pa._is_sibling_custom_sql(sib_step) is True

    empty_m = MacroDefinition(id="m_emp", name="Emp", input_column="v", output_column="vo", steps=[])
    assert preview_macro_transformations(empty_m, ["abc"], con=norm_con).output_values == ["abc"]

    pre_sql_m = _macro("m_pre_nfkc", "PreNfkc", "v", "vo", ["lower", "nfkc"])
    assert preview_macro_transformations(pre_sql_m, ["ABC"], con=norm_con).output_values == ["abc"]

    tbl_pa = pa.table({"__raw_val": pa.array(["a", None], type=pa.string())})
    plan_pa, _ = norm_pa._compile_pyarrow_plan([MacroStep(type="nfkc")], frozenset({"nfkc"}))
    out_pa = norm_pa._eval_plan_on_chunk(cur=norm_con, plan=plan_pa, chunk_tbl=tbl_pa, mask_nulls=True)
    norm_pa._write_dict_chunk(cur=norm_con, dt='"__tmp_kw_dict"', out_tbl=out_pa, created=False)
    norm_con.execute('DROP TABLE IF EXISTS "__tmp_kw_dict";')

    norm_con.execute("CREATE TABLE src_pa_ch AS SELECT 1 AS __row, '  \ufb01le  ' AS raw UNION ALL SELECT 2, NULL")
    m1 = _macro("m_ch1", "Ch1", "raw", "step1", ["nfkc", "upper"])
    m2 = _macro("m_ch2", "Ch2", "step1", "step2", ["nfkc"])
    materialize_table_macros(norm_con, "pa_ch", [m1, m2], ["__row", "raw"])
    assert norm_con.execute("SELECT step1, step2 FROM norm_pa_ch ORDER BY __row").fetchall() == [
        ("FILE", "FILE"),
        (None, None),
    ]

    jns: list[str] = []
    drops: list[str] = []
    norm_pa._apply_pyarrow_macro(
        cur=norm_con,
        idx=0,
        m=m1,
        me='"src"."raw"',
        src_from='"src_pa_ch" AS "src"',
        pa_ops=frozenset({"nfkc"}),
        jns=jns,
        drops=drops,
        d_by={},
    )
    for d in drops:
        norm_con.execute(d)

    norm_pa._stream_pyarrow_dict(
        cur=norm_con,
        dt='"__tmp_stream_kw"',
        sq_q='SELECT DISTINCT "raw" AS "__raw_val" FROM "src_pa_ch"',
        steps=[MacroStep(type="nfkc")],
        pa_ops=frozenset({"nfkc"}),
    )
    norm_con.execute('DROP TABLE IF EXISTS "__tmp_stream_kw";')
    monkeypatch.undo()


def test_pyarrow_stream_exact_batch_count_and_mask_nulls(
    norm_con: duckdb.DuckDBPyConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact batch loop bounds and mask_nulls computation in _stream_pyarrow_dict."""
    import fused_engine.normalize as norm_mod

    norm_con.execute("CREATE TABLE src_b2 AS SELECT 1 AS __row, 'a' AS v UNION ALL SELECT 2, 'b'")
    monkeypatch.setattr(norm_mod, "_PYARROW_BATCH_SIZE", 2)
    cancel_calls = 0

    def _count_cancel() -> None:
        nonlocal cancel_calls
        cancel_calls += 1

    norm_pa._stream_pyarrow_dict(
        norm_con,
        '"__b2_out"',
        'SELECT DISTINCT "v" AS "__raw_val" FROM "src_b2"',
        [MacroStep(type="nfkc")],
        frozenset({"nfkc"}),
        check_cancelled=_count_cancel,
    )
    assert cancel_calls == 1
    norm_con.execute('DROP TABLE IF EXISTS "__b2_out";')

    monkeypatch.setattr(norm_mod, "_PYARROW_BATCH_SIZE", 1)
    materialize_table_macros(norm_con, "b2", [_macro("mb1", "B1", "v", "vo", ["nfkc"])], ["__row", "v"])
    assert norm_con.execute("SELECT vo FROM norm_b2 ORDER BY __row").fetchall() == [("a",), ("b",)]

    seen_mask: list[bool] = []
    orig_eval = norm_pa._eval_plan_on_chunk

    def _spy_eval(cur: Any, plan: Any, chunk_tbl: Any, *, mask_nulls: bool) -> Any:
        seen_mask.append(mask_nulls)
        return orig_eval(cur, plan, chunk_tbl, mask_nulls=mask_nulls)

    monkeypatch.setattr(norm_pa, "_eval_plan_on_chunk", _spy_eval)
    for steps, exp_mask in (
        ([MacroStep(type="nfkc")], True),
        ([MacroStep(type="collapse_whitespace"), MacroStep(type="nfkc")], True),
        ([MacroStep(type="nfkc"), MacroStep(type="".join(["custom", "_sql"]))], False),
    ):
        seen_mask.clear()
        norm_pa._stream_pyarrow_dict(
            norm_con, '"__b2_mask"', 'SELECT DISTINCT "v" AS "__raw_val" FROM "src_b2"', steps, frozenset({"nfkc"})
        )
        assert seen_mask == [exp_mask, exp_mask]
        norm_con.execute('DROP TABLE IF EXISTS "__b2_mask";')


def test_runner_keyword_args_duck_enabled_preview_and_cp_metrics(
    norm_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify runner keyword-first args, duck-typed steps, _build_norm_select_sql, preview con check, and _cp math."""
    duck_ts: Any = SimpleNamespace(
        id="m_dts",
        name="DTS",
        input_column="v",
        output_column="vo",
        steps=[SimpleNamespace(type="token_sort", params={})],
    )
    ddls: list[str] = []
    jns: list[str] = []
    drops: list[str] = []
    d_by: dict[str, tuple[str, str]] = {}
    norm_runner._plan_sql_macro(None, 0, duck_ts, '"src"."v"', '"src_t" AS "src"', None, ddls, jns, drops, d_by)
    assert len(ddls) == 1

    duck_s2: Any = SimpleNamespace(
        id="m_ds2",
        name="DS2",
        input_column="v",
        output_column="v_s2",
        steps=[SimpleNamespace(type="org_simhash_128", params={})],
    )
    ddls_s2: list[str] = []
    norm_runner._plan_org_simhash_macro(
        cur=None,
        idx=0,
        m=duck_s2,
        me='"src"."v"',
        src_from='"src_t" AS "src"',
        pa_ops=frozenset(),
        ddls=ddls_s2,
        jns=[],
        drops=[],
        d_by={},
    )
    assert len(ddls_s2) == 1
    assert preview_macro_transformations(duck_s2, ["Acme"], con=norm_con).output_values[0] is not None

    duck_low: Any = SimpleNamespace(
        id="m_dlow", name="DLow", input_column="v", output_column="vo", steps=[SimpleNamespace(type="lower", params={})]
    )
    pv = preview_macro_transformations(duck_low, ["  Alice  ", None], con=norm_con)
    assert [r.input_value for r in pv.rows] == ["  Alice  ", None]

    phonetic_calls = 0

    def _spy_reg_ph(c: Any) -> None:
        nonlocal phonetic_calls
        phonetic_calls += 1
        register_phonetic_udfs(c)

    monkeypatch.setattr("fused_engine.normalize.runner.register_phonetic_udfs", _spy_reg_ph)
    preview_macro_transformations(_macro("m_p1", "P1", "v", "vo", ["lower"]), ["A"], con=norm_con)
    assert phonetic_calls == 0
    preview_macro_transformations(_macro("m_p2", "P2", "v", "vo", ["lower"]), ["A"], con=None)
    assert phonetic_calls == 1

    sql_no_row = norm_runner._build_norm_select_sql(
        source_name="t", raw_columns=["__a", "z"], ovw_low=set(), jns=[], drv={}
    )
    assert "row_number()" in sql_no_row
    non_interned_row = "".join(["__R", "OW"])
    sql_has_row = norm_runner._build_norm_select_sql(
        source_name="t", raw_columns=[non_interned_row, "z"], ovw_low=set(), jns=[], drv={}
    )
    assert "row_number()" not in sql_has_row

    norm_con.execute("CREATE TABLE src_kw AS SELECT 1 AS __row, 'Alpha Beta' AS org")
    m_rt = _macro("m_rtkw", "RT", "org", "org_rt", ["rare_token_idf"])
    norm_runner._plan_rare_token_macro(
        cur=norm_con,
        idx=0,
        m=m_rt,
        me='"src"."org"',
        src_from='"src_kw" AS "src"',
        sa='"src"',
        pa_ops=frozenset(),
        ddls=[],
        jns=[],
        drops=[],
        d_by={},
    )
    norm_runner._plan_one_macro(
        cur=norm_con,
        idx=0,
        m=_macro("m_okw", "O", "org", "org_low", ["lower"]),
        me='"src"."org"',
        src_from='"src_kw" AS "src"',
        sa='"src"',
        rt=None,
        pa_ops=frozenset(),
        ddls=[],
        jns=[],
        drops=[],
        d_by={},
    )
    norm_runner._run_norm_plan(cur=norm_con, source_name="kw", macros=[], raw_columns=["__row", "org"])
    assert norm_runner._exec_source_norm_sql(store=None, cur=norm_con, src="kw", eff=[], rcols=["__row", "org"]) == 1
    assert norm_runner._preview_rare_token_macro(
        c=norm_con, m_res=m_rt, sample_values=["Alpha", "Alpha"], link_type="link_only"
    ).output_values == ["['alpha']", "['alpha']"]

    rec_calls: list[dict[str, Any]] = []
    prog_calls: list[dict[str, Any]] = []
    fake_ctx: Any = SimpleNamespace(
        record_checkpoint=lambda *a, **kw: rec_calls.append({"args": a, **kw}),
        report_progress=lambda **kw: prog_calls.append(kw),
    )
    monkeypatch.setattr("fused_engine.normalize.runner.time.monotonic", lambda: 21.0)
    norm_runner._cp(fake_ctx, "z", "s", "o", 5, 10.0, 1, 3)
    norm_runner._cp(fake_ctx, "".join(["mater", "ialize"]), "s", "o", 5, 10.0, 2, 3)
    monkeypatch.setattr("fused_engine.normalize.runner.time.monotonic", lambda: 10.0)
    norm_runner._cp(fake_ctx, "init", "s", "o", 5, 10.0, 0, 3)
    assert [r["duration_ms"] for r in rec_calls] == [11000, 11000, 1]
    assert "rows_out" not in prog_calls[0]
    assert prog_calls[1]["rows_out"] == 5


def test_runner_ratios_profile_tf_cache_and_norm_one_guards(
    norm_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore
) -> None:
    """Verify _sample_distinct_ratios bounds, profile_ distinct ratios, tf cache invalidation, and _norm_one resume/stale guards."""
    norm_con.execute("CREATE TABLE src_one (c1 VARCHAR); INSERT INTO src_one VALUES ('x');")
    assert norm_runner._sample_distinct_ratios(norm_con, '"src_one"', ["c1"]) == {"c1": 1.0}

    norm_con.execute(
        "CREATE TABLE src_skew (c1 VARCHAR, c2 VARCHAR); "
        "INSERT INTO src_skew VALUES ('a','k'),('b','k'),('c','k'),('d','k');"
    )
    assert norm_runner._sample_distinct_ratios(norm_con, '"src_skew"', ["c1", "c2"]) == {"c1": 1.0, "c2": 0.25}

    class _MockRatCur:
        def __init__(self, row: tuple[Any, ...]) -> None:
            self._row = row

        def execute(self, *_a: Any) -> Any:
            return SimpleNamespace(fetchone=lambda: self._row)

    assert norm_runner._sample_distinct_ratios(_MockRatCur((2, 3)), '"t"', ["c1"]) == {"c1": 1.0}
    assert norm_runner._sample_distinct_ratios(_MockRatCur((2, None)), '"t"', ["c1"]) == {"c1": 0.0}

    norm_con.execute(
        "CREATE TABLE src_p1 (__row BIGINT, name VARCHAR); INSERT INTO src_p1 VALUES (1, 'a'), (2, 'b'); "
        "CREATE TABLE profile_p1 (column_name VARCHAR, distinct_count BIGINT, total_count BIGINT); "
        "INSERT INTO profile_p1 VALUES ('name', 1, 1);"
    )
    _, _, rts1 = _resolve_norm_inputs(norm_con, "p1", [_macro("mp1", "P1", "name", "name_l", ["lower"])])
    assert rts1 == {"name": 1.0}

    norm_con.execute(
        "CREATE TABLE src_p10 (__row BIGINT, name VARCHAR); INSERT INTO src_p10 VALUES (1, 'a'), (2, 'b'); "
        "CREATE TABLE profile_p10 (column_name VARCHAR, distinct_count BIGINT, total_count BIGINT); "
        "INSERT INTO profile_p10 VALUES ('name', 1, 10);"
    )
    _, _, rts10 = _resolve_norm_inputs(norm_con, "p10", [_macro("mp10", "P10", "name", "name_l", ["lower"])])
    assert rts10 == {"name": 0.1}

    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE OR REPLACE VIEW src_tf AS SELECT 1 AS __row, 'a' AS v")
    tf_stale = temp_project_store.cache_dir / "tf_stale.parquet"
    tf_stale.write_bytes(b"stale")
    _exec_source_norm_sql(temp_project_store, con, "tf", [], ["__row", "v"])
    assert not tf_stale.exists()

    tf_stale2 = temp_project_store.cache_dir / "tf_stale2.parquet"
    tf_stale2.write_bytes(b"stale2")
    _exec_source_norm_sql(SimpleNamespace(cache_dir=temp_project_store.cache_dir), con, "tf", [], ["__row", "v"])
    assert not tf_stale2.exists()

    con.execute(
        "CREATE OR REPLACE VIEW src_stale AS SELECT 1 AS __row, 'a' AS fn UNION ALL SELECT 2, 'b'; "
        "CREATE OR REPLACE TABLE norm_stale AS SELECT 1 AS __row, 'stale' AS fn;"
    )
    with temp_project_store.uow() as s:
        s.add(Job(id="j_stale", kind="normalize", status="running"))
    ctx_stale = JobContext("j_stale", "normalize", {"source_name": "stale"}, temp_project_store, threading.Event())
    assert _norm_one(ctx_stale, con, "stale", [_macro("ms", "S", "fn", "fn", ["upper"])], None, 0, 3) == 2

    ctx_stale.record_checkpoint(
        "materialize", "stale", output_path="norm_stale", row_count=2, duration_ms=1, status="done"
    )
    with pytest.raises(ValueError, match="Unknown macro step"):
        _norm_one(ctx_stale, con, "stale", [_macro("mbad", "Bad", "fn", "fn", ["no_such_step"])], None, 0, 3)


def test_runner_materialize_source_norm_and_target_resolution_edges(
    temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify materialize_table_macros, materialize_source_norm, _resolve_normalize_targets, and run_normalize_job link/corpus edges."""
    st = temp_project_store
    con = st.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE VIEW src_ma AS SELECT 1 AS __row, 'SharedTok OrphanTok' AS org; "
        "CREATE OR REPLACE VIEW src_mb AS SELECT 1 AS __row, 'SharedTok OtherTok' AS org;"
    )
    m_rt = MacroDefinition(
        id="mrt_edge",
        name="RT",
        input_column="org",
        output_column="org_rt",
        steps=[MacroStep(type="rare_token_idf", params={"min_df": 2, "max_df": 10, "top_k": 2})],
    )

    st.write_config(
        {**st.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "ma"}, {"name": "mb"}], "macros": []}
    )
    materialize_table_macros(con, "ma", [m_rt], ["__row", "org"], store=st, link_type="link_only")
    assert con.execute("SELECT org_rt FROM norm_ma").fetchone() == (["orphantok", "sharedtok"],)

    st.write_config(
        {**st.read_config(), "link_mode": "link_only", "sources": [{"name": "ma"}, {"name": "mb"}], "macros": []}
    )
    materialize_table_macros(con, "ma", [m_rt], ["__row", "org"], store=st)
    assert con.execute("SELECT org_rt FROM norm_ma").fetchone() == (["orphantok", "sharedtok"],)

    assert norm_runner._resolve_normalize_targets(None, {"sources": ["bad_item", {"name": "ma"}]}) == ["ma"]
    assert norm_runner._resolve_normalize_targets(
        "other", {"link_mode": "link_only", "sources": [{"name": "ma"}, {"name": "mb"}]}
    ) == ["other"]
    assert norm_runner._resolve_normalize_targets(
        "ma", {"link_mode": "dedupe_only", "sources": [{"name": "ma"}, {"name": "mb"}]}
    ) == ["ma"]
    assert norm_runner._resolve_normalize_targets(
        "ma", {"link_mode": "dedupe_only", "sources": [{"name": "ma", "incremental_delta": True}, {"name": "mb"}]}
    ) == ["ma"]

    # materialize_source_norm corpus resolution matrix
    assert materialize_source_norm(st, con, "ma", [m_rt]) == 1
    assert con.execute("SELECT org_rt FROM norm_ma").fetchone() == (["sharedtok"],)

    materialize_source_norm(st, con, "ma", [m_rt], corpus_sources=["ma"])
    assert con.execute("SELECT org_rt FROM norm_ma").fetchone() == (["orphantok", "sharedtok"],)

    st.write_config({**st.read_config(), "link_mode": "link_only", "sources": [{"name": "ma"}], "macros": []})
    materialize_source_norm(st, con, "ma", [m_rt], link_type="link_only")
    assert con.execute("SELECT org_rt FROM norm_ma").fetchone() == (["orphantok", "sharedtok"],)

    st.write_config(
        {
            **st.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "ma"}, {"name": "mb", "incremental_delta": True}],
            "macros": [],
        }
    )
    materialize_source_norm(st, con, "ma", [m_rt])
    assert con.execute("SELECT org_rt FROM norm_ma").fetchone() == ([],)

    non_map_store: Any = SimpleNamespace(read_config=lambda: None)
    assert materialize_source_norm(non_map_store, con, "ma", [m_rt]) == 1

    seen_corpus: list[Any] = []
    orig_exec = norm_runner._exec_source_norm_sql

    def _spy_exec(*a: Any, **kw: Any) -> int:
        seen_corpus.append(kw.get("corpus_sources"))
        return orig_exec(*a, **kw)

    monkeypatch.setattr(norm_runner, "_exec_source_norm_sql", _spy_exec)
    st.write_config({**st.read_config(), "link_mode": "link_only", "sources": [{"name": "ma"}, {"name": "mb"}]})
    materialize_source_norm(st, con, "ma", [m_rt])
    st.write_config({**st.read_config(), "link_mode": "link_only", "sources": [{"name": "ma"}, {"name": "missing_s"}]})
    materialize_source_norm(st, con, "ma", [m_rt])
    assert seen_corpus == [["ma", "mb"], None]
    monkeypatch.undo()

    # run_normalize_job link_only drops orphan vs dedupe_only + incremental_delta drops shared
    st.write_config(
        {
            **st.read_config(),
            "link_mode": "link_only",
            "sources": [{"name": "ma"}, {"name": "mb"}],
            "macros": [m_rt.model_dump()],
        }
    )
    with st.uow() as s:
        s.add_all(
            [
                Job(id="j_rn_lo", kind="normalize", status="running"),
                Job(id="j_rn_dd", kind="normalize", status="running"),
            ]
        )
    run_normalize_job(JobContext("j_rn_lo", "normalize", {}, st, threading.Event()))
    assert con.execute("SELECT org_rt FROM norm_ma").fetchone() == (["sharedtok"],)

    st.write_config(
        {
            **st.read_config(),
            "link_mode": "dedupe_only",
            "sources": [{"name": "ma"}, {"name": "mb", "incremental_delta": True}],
            "macros": [m_rt.model_dump()],
        }
    )
    run_normalize_job(JobContext("j_rn_dd", "normalize", {"source_name": "ma"}, st, threading.Event()))
    assert con.execute("SELECT org_rt FROM norm_ma").fetchone() == ([],)
    assert con.execute("SELECT org_rt FROM norm_mb").fetchone() == ([],)


def test_multiword_double_metaphone_sql_macro_and_pyarrow_fallback(
    norm_con: duckdb.DuckDBPyConnection, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fuse_double_metaphone SQL macro, return_mode='primary', and PyArrow fallback when macro is absent."""
    bare = duckdb.connect(":memory:")
    try:
        register_sql_macros(bare)
        assert "double_metaphone" in norm_pa._pyarrow_ops_for_cursor(bare)
    finally:
        bare.close()

    monkeypatch.setattr(norm_pa, "_has_duckdb_fn", lambda _cur, name: name == "double_metaphone")
    assert "double_metaphone" in norm_pa._pyarrow_ops_for_cursor(norm_con)
    monkeypatch.setattr(norm_pa, "_has_duckdb_fn", lambda _cur, _name: True)
    assert "double_metaphone" not in norm_pa._pyarrow_ops_for_cursor(norm_con)
    monkeypatch.undo()

    samples = ("John Smith", "Acme Corp", "Mary Jane Watson", "John   Smith", "John 123 Smith", "12345", None)
    vals_sql = ", ".join(f"({i + 1}, {norm_compiler.escape_literal(v)})" for i, v in enumerate(samples))
    macros = [
        _macro("m_dm_arr", "DMArray", "name", "name_dm", ["double_metaphone"]),
        MacroDefinition(
            id="m_dm_prim",
            name="DMPrimary",
            input_column="name",
            output_column="name_dm_prim",
            steps=[MacroStep(type="double_metaphone", params={"return_mode": "primary"})],
        ),
    ]
    expected = [
        (["JN SM0", "AN XMT"], "JN SM0"),
        (["AKM KRP"], "AKM KRP"),
        (["MR JN ATSN", "MR AN FTSN"], "MR JN ATSN"),
        (["JN SM0", "AN XMT"], "JN SM0"),
        (["JN SM0", "AN XMT"], "JN SM0"),
        ([], None),
        (None, None),
    ]

    norm_con.execute(f"CREATE TABLE src_mwdm (__row INT, name VARCHAR); INSERT INTO src_mwdm VALUES {vals_sql};")
    assert materialize_source_norm(temp_project_store, norm_con, "mwdm", macros) == len(samples)
    assert norm_con.execute("SELECT name_dm, name_dm_prim FROM norm_mwdm ORDER BY __row").fetchall() == expected

    no_macro_con = duckdb.connect(":memory:")
    try:
        register_phonetic_udfs(no_macro_con)
        assert "double_metaphone" in norm_pa._pyarrow_ops_for_cursor(no_macro_con)
        no_macro_con.execute(
            f"CREATE TABLE src_mwdm_pa (__row INT, name VARCHAR); INSERT INTO src_mwdm_pa VALUES {vals_sql};"
        )
        assert materialize_source_norm(temp_project_store, no_macro_con, "mwdm_pa", macros) == len(samples)
        assert (
            no_macro_con.execute("SELECT name_dm, name_dm_prim FROM norm_mwdm_pa ORDER BY __row").fetchall() == expected
        )
    finally:
        no_macro_con.close()
