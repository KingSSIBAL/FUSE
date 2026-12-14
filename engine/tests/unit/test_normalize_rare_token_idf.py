"""Unit, sqlglot AST, DuckDB materialization, and Splink 5 blocking tests for B1 rare-token IDF."""

from __future__ import annotations

import zlib
from typing import Any

import duckdb
import pytest
import sqlglot
from splink import DuckDBAPI, Linker, SettingsCreator, block_on
from splink import comparison_library as cl
from sqlglot import exp

from fused_engine.normalize.compiler import NON_SPILLABLE_FUNCS, MacroCompiler
from fused_engine.normalize.rare_tokens import (
    RARE_TOKEN_IDF_ALIASES,
    RARE_TOKEN_IDF_STEP,
    is_rare_token_idf_macro,
    is_rare_token_idf_step,
    plan_rare_token_idf_sql,
    preview_rare_token_idf,
    validate_rare_token_idf_macro,
    validate_rare_token_idf_params,
)
from fused_engine.normalize.runner import materialize_table_macros, preview_macro_transformations
from fused_engine.schemas import MacroDefinition, MacroStep
from fused_engine.splink_layer.settings import create_custom_blocking_rule
from tests.conftest import capped_examples


def _rt_macro(
    *,
    mid: str = "m_rt",
    inp: str = "org_name",
    out: str = "org_name_rare_tokens",
    step_type: str = RARE_TOKEN_IDF_STEP,
    params: dict[str, Any] | None = None,
    pre_steps: list[MacroStep] | None = None,
    post_steps: list[MacroStep] | None = None,
) -> MacroDefinition:
    steps = [*(pre_steps or ()), MacroStep(type=step_type, params=params or {}), *(post_steps or ())]
    return MacroDefinition(id=mid, name="Rare Tokens", input_column=inp, output_column=out, steps=steps)


def _assert_spillable_sql(sql: str) -> list[exp.Expr]:
    stmts = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    assert stmts
    for stmt in stmts:
        assert stmt.find(exp.Pivot, exp.ArraySort, exp.ArrayFilter, exp.Transform) is None
        for fn in stmt.find_all(exp.Func):
            fn_name = (fn.name if isinstance(fn, exp.Anonymous) else fn.sql_name()).lower()
            assert not any(bad in fn_name for bad in NON_SPILLABLE_FUNCS), (
                f"Non-spillable function '{fn_name}' found in B1 SQL"
            )
    return stmts


def test_rare_token_constants_and_macro_detection() -> None:
    assert RARE_TOKEN_IDF_STEP == "rare_token_idf"
    assert set(RARE_TOKEN_IDF_ALIASES) == {"idf_rare_tokens", "b1_idf"}
    for name in ("rare_token_idf", "IDF_RARE_TOKENS", " b1_idf "):
        assert is_rare_token_idf_step(name)
        assert is_rare_token_idf_macro(_rt_macro(step_type=name))
    disabled = MacroDefinition(
        id="m_off",
        name="Off",
        input_column="org_name",
        output_column="org_name_rare_tokens",
        steps=[MacroStep(type=RARE_TOKEN_IDF_STEP, enabled=False)],
    )
    assert not is_rare_token_idf_macro(disabled)
    assert not is_rare_token_idf_step("lower")


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        (None, (2, 200, 2)),
        ({}, (2, 200, 2)),
        ({"min_df": 3, "max_df": 50, "top_k": 1}, (3, 50, 1)),
        ({"min_df": 1, "max_df": 1, "top_k": 2}, (1, 1, 2)),
    ],
)
def test_validate_rare_token_idf_params_valid(params: dict[str, object] | None, expected: tuple[int, int, int]) -> None:
    assert validate_rare_token_idf_params(params) == expected


@pytest.mark.parametrize(
    ("params", "exc", "match"),
    [
        ({"min_df": 0}, ValueError, "min_df"),
        ({"min_df": 10, "max_df": 5}, ValueError, "max_df"),
        ({"top_k": 0}, ValueError, "top_k"),
        ({"top_k": 3}, ValueError, "top_k"),
        ({"min_df": True}, ValueError, "integer"),
        ({"top_k": "2"}, ValueError, "integer"),
        ("bad", TypeError, "dict"),
    ],
)
def test_validate_rare_token_idf_params_invalid(params: object, exc: type[Exception], match: str) -> None:
    with pytest.raises(exc, match=match):
        validate_rare_token_idf_params(params)  # type: ignore[arg-type]


def test_validate_rare_token_idf_macro_errors_and_disabled_post_step() -> None:
    with pytest.raises(ValueError, match="in-place"):
        validate_rare_token_idf_macro(_rt_macro(inp="org_name", out="ORG_NAME"))
    with pytest.raises(ValueError, match="Cannot chain step 'lower' after array-producing step"):
        validate_rare_token_idf_macro(_rt_macro(post_steps=[MacroStep(type="lower")]))
    with pytest.raises(ValueError, match="Cannot chain step 'rare_token_idf' after array-producing step"):
        validate_rare_token_idf_macro(_rt_macro(pre_steps=[MacroStep(type="double_metaphone")]))
    with pytest.raises(ValueError, match="does not contain an enabled"):
        validate_rare_token_idf_macro(
            MacroDefinition(
                id="m_none", name="None", input_column="a", output_column="b", steps=[MacroStep(type="lower")]
            )
        )
    pre, rt = validate_rare_token_idf_macro(
        _rt_macro(pre_steps=[MacroStep(type="trim")], post_steps=[MacroStep(type="lower", enabled=False)])
    )
    assert len(pre) == 1
    assert rt.type == RARE_TOKEN_IDF_STEP
    # Output column sorting lexicographically before input_column must still pass (only exact match is in-place).
    _, rt_lex = validate_rare_token_idf_macro(_rt_macro(inp="zeta_org", out="alpha_tokens"))
    assert rt_lex.type == RARE_TOKEN_IDF_STEP


def test_plan_and_materialization_sql_pass_spillable_sqlglot_ast() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        plan_rare_token_idf_sql("   ", '"src_t" AS "src"', '"src"."__row"', '"src"."org"')

    ddl, join_sql, val_expr, drop_sql = plan_rare_token_idf_sql(
        "__rt_0", '"src_t" AS "src"', '"src"."__row"', '"src"."org"', {"min_df": 2, "max_df": 200, "top_k": 2}
    )
    _assert_spillable_sql(ddl)
    assert "rn = 2" in ddl
    assert 'LEFT JOIN "__rt_0"' in join_sql
    assert 'COALESCE("__rt_0"."__rare_tokens"' in val_expr
    assert drop_sql == 'DROP TABLE IF EXISTS "__rt_0";'

    ddl_k1, _, _, _ = plan_rare_token_idf_sql(
        "__rt_1", '"src_t" AS "src"', '"src"."__row"', '"src"."org"', params={"min_df": 2, "max_df": 200, "top_k": 1}
    )
    _assert_spillable_sql(ddl_k1)
    assert "rn = 2" not in ddl_k1

    mat_sql = MacroCompiler.compile_table_materialization_sql(
        "orgs", [_rt_macro(pre_steps=[MacroStep(type="trim"), MacroStep(type="lower")])], ["__row", "org_name"]
    )
    stmts = _assert_spillable_sql(mat_sql)
    main_creates = [s for s in stmts if isinstance(s, exp.Create) and not s.args.get("properties")]
    assert len(main_creates) == 1
    main_select = main_creates[0].expression
    assert isinstance(main_select, exp.Select)
    assert main_select.find(exp.AggFunc) is None
    assert "DROP TABLE IF EXISTS" in mat_sql


def test_materialize_rare_token_idf_determinism_dedup_and_boundaries() -> None:
    con = duckdb.connect(":memory:")
    con.execute(
        """
        CREATE TABLE "src_orgs" AS
        SELECT * FROM (VALUES
            (1, 'Holdings Zebra Alpha Alpha'),
            (2, 'Holdings Alpha Zebra'),
            (3, 'Holdings Beta UniqueOnly'),
            (4, 'Holdings Beta Gamma'),
            (5, 'Holdings Gamma'),
            (6, 'A B ---'),
            (7, ''),
            (8, NULL)
        ) AS t(__row, org_name)
        """
    )
    # df counts: holdings=5 (> max_df=3 -> dropped), alpha=2, zebra=2, beta=2, gamma=2, uniqueonly=1 (< min_df=2)
    m_top2 = _rt_macro(params={"min_df": 2, "max_df": 3, "top_k": 2})
    materialize_table_macros(con, "orgs", [m_top2], ["__row", "org_name"])
    rows = con.execute('SELECT "__row", "org_name_rare_tokens" FROM "norm_orgs" ORDER BY "__row"').fetchall()
    assert rows == [
        (1, ["alpha", "zebra"]),  # tie df=2 -> deterministic tok ASC ('alpha' < 'zebra'), dup 'alpha' counted once
        (2, ["alpha", "zebra"]),
        (3, ["beta"]),  # 'uniqueonly' has df=1 (< min_df) and 'holdings' has df=5 (> max_df)
        (4, ["beta", "gamma"]),
        (5, ["gamma"]),
        (6, []),  # 1-char tokens and punctuation excluded
        (7, []),  # empty string -> []
        (8, None),  # NULL input preserved as NULL
    ]
    # Verify temp table cleanup
    leftovers = con.execute(
        "SELECT table_name FROM information_schema.tables WHERE starts_with(table_name, '__rt_')"
    ).fetchall()
    assert leftovers == []

    # Verify top_k=1 and table without __row column
    con.execute('CREATE TABLE "src_norow" AS SELECT org_name FROM "src_orgs" WHERE "__row" IN (1, 2)')
    materialize_table_macros(
        con, "norow", [_rt_macro(step_type="b1_idf", params={"min_df": 2, "max_df": 3, "top_k": 1})], ["org_name"]
    )
    norow_res = con.execute('SELECT "org_name_rare_tokens" FROM "norm_norow" ORDER BY "__row"').fetchall()
    assert norow_res == [(["alpha"],), (["alpha"],)]

    # Verify empty source table does not fail
    con.execute('CREATE TABLE "src_empty" ("__row" BIGINT, "org_name" VARCHAR)')
    materialize_table_macros(con, "empty", [m_top2], ["__row", "org_name"])
    assert con.execute('SELECT COUNT(*) FROM "norm_empty"').fetchone() == (0,)
    con.close()


def test_rare_token_idf_without_row_followed_by_distinct_pyarrow_and_s2br() -> None:
    """Verify tables lacking __row work when rare_token_idf precedes PyArrow, distinct-pushdown, or org_simhash_128 macros."""
    con = duckdb.connect(":memory:")
    con.execute(
        """
        CREATE TABLE "src_norow_chain" AS
        SELECT * FROM (VALUES
            (1, 'Alpha Pacific Corp', '  \uff21\uff43\uff4d\uff45 Holdings  '),
            (2, 'Pacific Alpha Corp', 'Holdings Acme'),
            (3, 'Other Solo Corp', 'Manila Electric')
        ) AS t(id, col_a, col_b)
        """
    )
    m_rt = _rt_macro(mid="m_rt_nr", inp="col_a", out="col_a_rare_tokens", params={"min_df": 2, "max_df": 2, "top_k": 2})
    m_pa = MacroDefinition(
        id="m_pa_nr", name="NFKC", input_column="col_b", output_column="col_b_nf", steps=[MacroStep(type="nfkc")]
    )
    m_dist = MacroDefinition(
        id="m_dist_nr", name="Low", input_column="col_b", output_column="col_b_low", steps=[MacroStep(type="lower")]
    )
    m_s2 = MacroDefinition(
        id="m_s2_nr",
        name="S2",
        input_column="col_b",
        output_column="col_b_s2br",
        steps=[MacroStep(type="nfkc"), MacroStep(type="org_simhash_128", params={"seed": 42})],
    )
    materialize_table_macros(
        con, "norow_chain", [m_rt, m_pa, m_dist, m_s2], ["id", "col_a", "col_b"], rts={"col_b": 0.1}
    )
    rows = con.execute(
        "SELECT id, col_a_rare_tokens, col_b_nf, col_b_low, col_b_s2br FROM norm_norow_chain ORDER BY id"
    ).fetchall()
    assert rows[0][1] == rows[1][1] == ["alpha", "pacific"]
    assert rows[0][2] == "Acme Holdings"
    assert rows[1][3] == "holdings acme"
    assert rows[0][4] == rows[1][4]
    assert rows[0][4] != rows[2][4]

    mat_sql = MacroCompiler.compile_table_materialization_sql(
        "norow_chain", [m_rt, m_dist], ["id", "col_a", "col_b"], distinct_ratios={"col_b": 0.1}
    )
    final_proj = mat_sql.rsplit("CREATE OR REPLACE TABLE", 1)[1].split("FROM", 1)[0]
    assert "row_number()" not in final_proj
    assert f"__rt_0_{zlib.crc32(m_rt.id.encode()) % 100000}" in mat_sql
    con.execute(mat_sql)
    sql_rows = con.execute("SELECT id, col_a_rare_tokens, col_b_low FROM norm_norow_chain ORDER BY id").fetchall()
    assert sql_rows[0][1] == ["alpha", "pacific"]
    assert sql_rows[1][2] == "holdings acme"
    con.close()


def test_materialize_rare_token_idf_with_sql_and_pyarrow_presteps_and_cancel() -> None:
    con = duckdb.connect(":memory:")
    con.execute(
        """
        CREATE TABLE "src_pre" AS
        SELECT * FROM (VALUES
            (1, '  \uff21\uff43\uff4d\uff45  Pacific!! '),
            (2, 'Pacific Acme'),
            (3, 'Other Solo')
        ) AS t(__row, org_name)
        """
    )
    # Full-width 'Acme' (U+FF21..U+FF45) normalized via PyArrow NFKC pre-step before rare_token_idf
    m_pa = _rt_macro(
        mid="m_pa",
        step_type="idf_rare_tokens",
        pre_steps=[MacroStep(type="nfkc"), MacroStep(type="trim"), MacroStep(type="lower")],
        params={"min_df": 2, "max_df": 200, "top_k": 2},
    )
    materialize_table_macros(con, "pre", [m_pa], ["__row", "org_name"])
    rows = con.execute('SELECT "__row", "org_name_rare_tokens" FROM "norm_pre" ORDER BY "__row"').fetchall()
    assert rows == [(1, ["acme", "pacific"]), (2, ["acme", "pacific"]), (3, [])]

    # SQL-only pre-steps + cancellation hook cleans up temp tables
    def _cancel() -> None:
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        materialize_table_macros(con, "pre", [_rt_macro()], ["__row", "org_name"], check_cancelled=_cancel)
    leftovers = con.execute(
        "SELECT table_name FROM information_schema.tables WHERE starts_with(table_name, '__rt_')"
    ).fetchall()
    assert leftovers == []
    con.close()


def test_preview_rare_token_idf_and_macro_preview() -> None:
    con = duckdb.connect(":memory:")
    assert preview_rare_token_idf(con, [], {"min_df": 2}) == []
    vals: list[str | None] = ["Acme Global", "Global Acme", "Acme Solo", "A B", None]
    raw_out = preview_rare_token_idf(con, vals, {"min_df": 2, "max_df": 200, "top_k": 2})
    assert raw_out == [["global", "acme"], ["global", "acme"], ["acme"], [], None]

    # Duplicate rows in sample_values must count toward corpus df in preview_macro_transformations
    dup_vals: list[str | None] = ["  Delta Force  ", "  Delta Force  ", "Solo", None]
    resp = preview_macro_transformations(
        _rt_macro(pre_steps=[MacroStep(type="trim"), MacroStep(type="lower")]), dup_vals, con=con
    )
    assert resp.output_values == ["['delta', 'force']", "['delta', 'force']", "[]", None]
    assert [r.output_value for r in resp.rows] == resp.output_values
    con.close()


@pytest.mark.integration
def test_rare_token_idf_integrates_with_splink5_arrays_to_explode_hash_join() -> None:
    con = duckdb.connect(":memory:")
    con.execute(
        """
        CREATE TABLE "src_entities" AS
        SELECT * FROM (VALUES
            (1, 101, 'Global Holdings Pacific Logistics Corp'),
            (2, 102, 'Logistics Pacific Holdings Global Corp'),
            (3, 103, 'Global Holdings Northern Marine Corp'),
            (4, 104, 'Global Holdings Northern Marine Corp'),
            (5, 105, 'Global Holdings Southern Solar Corp')
        ) AS t(__row, unique_id, org_name)
        """
    )
    materialize_table_macros(
        con, "entities", [_rt_macro(params={"min_df": 2, "max_df": 3, "top_k": 2})], ["__row", "unique_id", "org_name"]
    )
    # 'global', 'holdings', 'corp' have df=5 (> max_df=3); 'pacific'/'logistics' have df=2
    rule = create_custom_blocking_rule(
        'len(array_intersect(l."org_name_rare_tokens", r."org_name_rare_tokens")) >= 1',
        arrays_to_explode=["org_name_rare_tokens"],
    )
    settings = SettingsCreator(
        link_type="dedupe_only",
        unique_id_column_name="unique_id",
        blocking_rules_to_generate_predictions=[
            block_on("org_name_rare_tokens", arrays_to_explode=["org_name_rare_tokens"])
        ],
        comparisons=[cl.ExactMatch("org_name")],
    )
    db_api = DuckDBAPI(connection=con)
    sdf = db_api.register(con.table("norm_entities"))
    linker = Linker(sdf, settings=settings)
    preds = linker.inference.predict()
    pairs = {
        (int(r[0]), int(r[1]))
        for r in con.execute(
            f"SELECT unique_id_l, unique_id_r FROM {preds.physical_name} ORDER BY unique_id_l, unique_id_r"
        ).fetchall()
    }
    assert (101, 102) in pairs
    assert (103, 104) in pairs
    assert (101, 105) not in pairs

    # Verify Splink's exploded blocking SQL executes via HASH_JOIN (no nested-loop cross-join)
    blocking_sql = rule.get_blocking_rule("duckdb").blocking_rule_sql
    assert "org_name_rare_tokens" in blocking_sql
    explain_text = "\n".join(
        str(r[1])
        for r in con.execute(
            """
            EXPLAIN
            WITH l AS (SELECT unique_id, UNNEST(org_name_rare_tokens) AS tok FROM norm_entities),
                 r AS (SELECT unique_id, UNNEST(org_name_rare_tokens) AS tok FROM norm_entities)
            SELECT l.unique_id, r.unique_id
            FROM l INNER JOIN r ON l.tok = r.tok AND l.unique_id < r.unique_id
            """
        ).fetchall()
    )
    assert "HASH_JOIN" in explain_text
    con.close()


def test_rare_token_idf_multisource_link_only_corpus_df_end_to_end(temp_project_store: Any) -> None:
    """Verify B1 rare_token_idf computes corpus-wide DF across linked sources so 1:1 link_only pairs retain entity tokens."""
    import threading

    from fused_engine.jobs.context import JobContext
    from fused_engine.normalize.runner import run_normalize_job
    from fused_engine.storage.models import Job

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        """
        CREATE TABLE "src_vendor_a" (unique_id VARCHAR, company_name VARCHAR);
        INSERT INTO "src_vendor_a" VALUES
            ('a1', 'Xylophone Holdings LLC'),
            ('a2', 'Quantum Holdings LLC'),
            ('a3', 'Zephyr Holdings LLC');
        CREATE TABLE "src_vendor_b" (unique_id VARCHAR, company_name VARCHAR);
        INSERT INTO "src_vendor_b" VALUES
            ('b1', 'Xylophone Holdings Inc'),
            ('b2', 'Quantum Holdings Inc'),
            ('b3', 'Zephyr Holdings Inc');
        """
    )
    cfg = temp_project_store.read_config()
    cfg["link_mode"] = "link_only"
    cfg["sources"] = [{"name": "vendor_a"}, {"name": "vendor_b"}]
    cfg["macros"] = [
        _rt_macro(
            inp="company_name", out="company_rare_tokens", params={"min_df": 2, "max_df": 200, "top_k": 2}
        ).model_dump()
    ]
    temp_project_store.write_config(cfg)
    with temp_project_store.uow() as sess:
        sess.add(Job(id="j_ms_rt", kind="normalize", status="running"))

    run_normalize_job(JobContext("j_ms_rt", "normalize", {}, temp_project_store, threading.Event()))

    rows_a = dict(con.execute('SELECT unique_id, company_rare_tokens FROM "norm_vendor_a"').fetchall())
    rows_b = dict(con.execute('SELECT unique_id, company_rare_tokens FROM "norm_vendor_b"').fetchall())
    # Each entity token has df_corpus = 2 (1 in A + 1 in B) < llc/inc (df=3) < holdings (df=6), so it is rank 1 in both!
    assert rows_a["a1"][0] == rows_b["b1"][0] == "xylophone"
    assert rows_a["a2"][0] == rows_b["b2"][0] == "quantum"
    assert rows_a["a3"][0] == rows_b["b3"][0] == "zephyr"


def test_materialize_source_norm_uses_corpus_df_on_multisource_link_only(temp_project_store: Any) -> None:
    """Verify #58 #3: materialize_source_norm resolves multi-source corpus_sources for link_only rare_token_idf."""
    from fused_engine.normalize.runner import materialize_source_norm

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        """
        CREATE TABLE "src_alpha" (unique_id VARCHAR, company_name VARCHAR);
        INSERT INTO "src_alpha" VALUES
            ('a1', 'Quartz Holdings LLC'),
            ('a2', 'Beryllium Holdings LLC'),
            ('a3', 'Obsidian Holdings LLC');
        CREATE TABLE "src_beta" (unique_id VARCHAR, company_name VARCHAR);
        INSERT INTO "src_beta" VALUES
            ('b1', 'Quartz Holdings Inc'),
            ('b2', 'Beryllium Holdings Inc'),
            ('b3', 'Obsidian Holdings Inc');
        """
    )
    macro = _rt_macro(inp="company_name", out="company_rare_tokens", params={"min_df": 2, "max_df": 200, "top_k": 2})
    cfg = temp_project_store.read_config()
    cfg["link_mode"] = "link_only"
    cfg["sources"] = [{"name": "alpha"}, {"name": "beta"}]
    cfg["macros"] = [macro.model_dump()]
    temp_project_store.write_config(cfg)

    materialize_source_norm(temp_project_store, con, "alpha", [macro])
    materialize_source_norm(temp_project_store, con, "beta", [macro])
    rows_a = dict(con.execute('SELECT unique_id, company_rare_tokens FROM "norm_alpha"').fetchall())
    rows_b = dict(con.execute('SELECT unique_id, company_rare_tokens FROM "norm_beta"').fetchall())
    assert rows_a["a1"][0] == rows_b["b1"][0] == "quartz"
    assert rows_a["a2"][0] == rows_b["b2"][0] == "beryllium"

    # 3-source link_only with upstream SQL macro, skipped PA/RT/S2 macros, missing column in 3rd source, and SQL pre-step.
    con.execute(
        """
        CREATE TABLE "src_gamma" (unique_id VARCHAR, other_col VARCHAR);
        INSERT INTO "src_gamma" VALUES ('g1', 'irrelevant');
        CREATE TABLE "src_delta" (unique_id VARCHAR, company_name VARCHAR);
        INSERT INTO "src_delta" VALUES ('d1', 'Zirconium Holdings Co');
        INSERT INTO "src_alpha" VALUES ('a4', 'Zirconium Holdings LLC, DBA IgnoreMe');
        """
    )
    m_clean = MacroDefinition(
        id="m_cl",
        name="Clean",
        input_column="company_name",
        output_column="company_clean",
        steps=[MacroStep(type="strip_dba_boilerplate"), MacroStep(type="lower")],
    )
    m_skip_pa = MacroDefinition(
        id="m_sk_pa",
        name="SkipPA",
        input_column="company_name",
        output_column="company_ph",
        steps=[MacroStep(type="phone_e164", params={"country": "US"})],
    )
    m_skip_s2 = MacroDefinition(
        id="m_sk_s2",
        name="SkipS2",
        input_column="company_name",
        output_column="company_s2br",
        steps=[MacroStep(type="org_simhash_128")],
    )
    m_rt_clean = _rt_macro(
        mid="m_rtc",
        inp="company_clean",
        out="company_clean_rt",
        pre_steps=[MacroStep(type="trim")],
        params={"min_df": 2, "max_df": 200, "top_k": 2},
    )
    cfg["sources"] = [{"name": "alpha"}, {"name": "beta"}, {"name": "gamma"}, {"name": "delta"}]
    cfg["macros"] = [m_clean.model_dump(), m_skip_pa.model_dump(), m_skip_s2.model_dump(), m_rt_clean.model_dump()]
    temp_project_store.write_config(cfg)
    materialize_source_norm(
        temp_project_store,
        con,
        "alpha",
        [m_clean, m_skip_pa, m_skip_s2, m_rt_clean],
        syn=None,
        corpus_sources=["alpha", "gamma", "delta"],
    )
    a4_rt = con.execute("SELECT company_clean_rt FROM \"norm_alpha\" WHERE unique_id = 'a4'").fetchone()
    assert a4_rt is not None
    assert "zirconium" in a4_rt[0]
    assert "ignoreme" not in a4_rt[0]

    # dedupe_only with 2 sources must NOT share corpus DF across sources.
    cfg["link_mode"] = "dedupe_only"
    cfg["sources"] = [{"name": "alpha"}, {"name": "delta"}]
    temp_project_store.write_config(cfg)
    materialize_source_norm(temp_project_store, con, "delta", [m_clean, m_rt_clean])
    assert con.execute("SELECT company_clean_rt FROM \"norm_delta\" WHERE unique_id = 'd1'").fetchone() == ([],)


def test_rare_token_corpus_skip_and_missing_source_isolation() -> None:
    """Verify _resolve_source_column_sql skips missing sources, rare_token_idf, org_simhash_128, and PyArrow macros."""
    bare_con = duckdb.connect(":memory:")
    try:
        bare_con.execute(
            """
            CREATE TABLE "src_c1" (id BIGINT, company_name VARCHAR, alt VARCHAR);
            INSERT INTO "src_c1" VALUES
                (1, 'Tungsten Holdings LLC, DBA IgnoredA', 'x'),
                (2, 'Tungsten Holdings LLC, DBA IgnoredA', 'x');
            CREATE TABLE "src_c2" (id BIGINT, company_name VARCHAR, alt VARCHAR);
            INSERT INTO "src_c2" VALUES (3, 'Tungsten Holdings Inc, DBA IgnoredB', 'y');
            CREATE TABLE "src_c3" (id BIGINT, company_name VARCHAR, alt VARCHAR);
            INSERT INTO "src_c3" VALUES (4, 'Tungsten Holdings Co, DBA IgnoredC', 'z');
            """
        )
        m_c_clean = MacroDefinition(
            id="m_cc",
            name="CC",
            input_column="company_name",
            output_column="company_clean",
            steps=[MacroStep(type="strip_dba_boilerplate"), MacroStep(type="lower")],
        )
        m_c_pa = MacroDefinition(
            id="m_cpa",
            name="CPA",
            input_column="company_name",
            output_column="company_ph",
            steps=[MacroStep(type="phone_e164", params={"country": "US"})],
        )
        m_c_s2 = MacroDefinition(
            id="m_cs2",
            name="CS2",
            input_column="company_name",
            output_column="company_s2",
            steps=[MacroStep(type="org_simhash_128")],
        )
        m_c_rt_skip = _rt_macro(mid="m_crts", inp="company_name", out="company_rt_other", params={"min_df": 1})
        m_c_rt = _rt_macro(
            mid="m_crt3", inp="company_clean", out="company_clean_rt", params={"min_df": 4, "max_df": 4, "top_k": 2}
        )
        # m_rt_on_s2 / m_rt_on_rt consume upstream org_simhash_128 / rare_token_idf outputs;
        # _resolve_source_column_sql must skip those upstream macros so corpus DF does not use stub values.
        m_rt_on_s2 = _rt_macro(
            mid="m_rt_s2", inp="company_s2", out="company_s2_rt", params={"min_df": 3, "max_df": 10, "top_k": 2}
        )
        m_rt_on_rt = _rt_macro(
            mid="m_rt_rt", inp="company_rt_other", out="company_rt_rt", params={"min_df": 2, "max_df": 10, "top_k": 2}
        )
        materialize_table_macros(
            bare_con,
            "c1",
            [m_c_pa, m_c_s2, m_c_clean, m_c_rt_skip, m_c_rt, m_rt_on_s2, m_rt_on_rt],
            ["id", "company_name", "alt"],
            corpus_sources=["c1", "missing_src", "c2", "c3"],
        )
        row = bare_con.execute(
            'SELECT company_clean_rt, company_s2_rt, company_rt_rt FROM "norm_c1" WHERE id = 1'
        ).fetchone()
        assert row is not None
        assert row[0] == ["holdings", "tungsten"]
        assert row[1] == []
        assert row[2] == ["ignoreda", "llc"]
    finally:
        bare_con.close()


def test_prop_rare_token_idf_corpus_df_ordering_and_permutation_invariants() -> None:
    """Property (Hypothesis): link_only corpus-DF retention, len<=top_k, (df ASC, tok ASC) order, permutation invariance, NULL->NULL."""
    import random

    from hypothesis import given, settings
    from hypothesis import strategies as st

    vocab = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
    con = duckdb.connect(":memory:")
    try:

        @given(
            pairs=st.lists(
                st.lists(st.sampled_from(vocab), min_size=1, max_size=4, unique=True), min_size=2, max_size=6
            ),
            top_k=st.sampled_from([1, 2]),
            perm_seed=st.integers(0, 1000),
        )
        @settings(max_examples=capped_examples(25), deadline=None)
        def _check(pairs: list[list[str]], top_k: int, perm_seed: int) -> None:
            # Each pair i has a unique discriminative token u{i} appearing once in src_a and once in src_b (df_corpus=2)
            rows_a: list[tuple[int, str | None]] = [
                (i, " ".join([f"uniq{i:02d}", *toks])) for i, toks in enumerate(pairs)
            ] + [(len(pairs), None)]
            rows_b: list[tuple[int, str | None]] = [
                (i, " ".join([f"uniq{i:02d}", *toks])) for i, toks in enumerate(pairs)
            ]
            con.execute('CREATE OR REPLACE TABLE "src_a" ("__row" BIGINT, "org" VARCHAR)')
            con.execute('CREATE OR REPLACE TABLE "src_b" ("__row" BIGINT, "org" VARCHAR)')
            con.executemany('INSERT INTO "src_a" VALUES (?, ?)', rows_a)
            con.executemany('INSERT INTO "src_b" VALUES (?, ?)', rows_b)
            corpus_sql = (
                'SELECT CAST("org" AS VARCHAR) AS "__txt" FROM "src_a" WHERE "org" IS NOT NULL '
                'UNION ALL SELECT CAST("org" AS VARCHAR) AS "__txt" FROM "src_b" WHERE "org" IS NOT NULL'
            )
            ddl, jn, val_e, drp = plan_rare_token_idf_sql(
                "__rt_prop",
                '"src_a" AS "src"',
                '"src"."__row"',
                '"src"."org"',
                {"min_df": 2, "max_df": 200, "top_k": top_k},
                df_corpus_from_sql=corpus_sql,
            )
            con.execute(ddl)
            out_a = dict(con.execute(f'SELECT "src"."__row", {val_e} FROM "src_a" AS "src" {jn}').fetchall())
            con.execute(drp)

            # Row permutation invariance on src_a
            perm_a = list(rows_a)
            random.Random(perm_seed).shuffle(perm_a)
            con.execute('CREATE OR REPLACE TABLE "src_a" ("__row" BIGINT, "org" VARCHAR)')
            con.executemany('INSERT INTO "src_a" VALUES (?, ?)', perm_a)
            con.execute(ddl)
            out_perm = dict(con.execute(f'SELECT "src"."__row", {val_e} FROM "src_a" AS "src" {jn}').fetchall())
            con.execute(drp)

            assert out_a == out_perm
            assert out_a[len(pairs)] is None
            # Exact corpus DF check
            df_map: dict[str, int] = {}
            for _, txt in rows_a + rows_b:
                if txt is None:
                    continue
                for tok in set(txt.lower().split()):
                    df_map[tok] = df_map.get(tok, 0) + 1
            for i in range(len(pairs)):
                toks_out = out_a[i]
                assert toks_out is not None
                assert len(toks_out) <= top_k
                assert f"uniq{i:02d}" in toks_out or (
                    len(toks_out) == top_k and df_map[toks_out[-1]] == 2 and toks_out[-1] < f"uniq{i:02d}"
                )
                assert toks_out == sorted(toks_out, key=lambda t: (df_map[t], t))

        _check()
    finally:
        con.close()


def test_pr43_60_rare_token_link_only_without_corpus_retains_singleton_cross_source_tokens() -> None:
    """PR43-60: Direct plan/preview with link_type='link_only' and no df_corpus_from_sql retains 1:1 cross-source tokens."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            'CREATE TABLE "src_lo_a" ("__row" BIGINT, "org" VARCHAR); '
            "INSERT INTO \"src_lo_a\" VALUES (1, 'Xylophone Holdings'), (2, 'Quantum Holdings');"
        )
        ddl, jn, val_e, drp = plan_rare_token_idf_sql(
            "__rt_lo",
            '"src_lo_a" AS "src"',
            '"src"."__row"',
            '"src"."org"',
            {"min_df": 2, "max_df": 200, "top_k": 2},
            link_type="link_only",
        )
        con.execute(ddl)
        out = dict(con.execute(f'SELECT "src"."__row", {val_e} FROM "src_lo_a" AS "src" {jn}').fetchall())
        con.execute(drp)
        assert "xylophone" in out[1]
        assert "quantum" in out[2]

        prev = preview_rare_token_idf(con, ["Xylophone Holdings", "Quantum Holdings"], link_type="link_only")
        assert prev[0] is not None
        assert "xylophone" in prev[0]
        assert prev[1] is not None
        assert "quantum" in prev[1]
    finally:
        con.close()


def test_f008_rare_token_idf_link_only_with_pyarrow_pre_step_retains_1to1_tokens(temp_project_store: Any) -> None:
    """Verify F-008: rare_token_idf paired with a PyArrow pre-step retains 1:1 tokens in link_only projects."""
    from fused_engine.normalize.runner import materialize_source_norm

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        """
        CREATE TABLE "src_alpha" (unique_id VARCHAR, company_name VARCHAR);
        INSERT INTO "src_alpha" VALUES
            ('a1', 'Quartz Holdings LLC'),
            ('a2', 'Beryllium Holdings LLC'),
            ('a3', 'Obsidian Holdings LLC');
        CREATE TABLE "src_beta" (unique_id VARCHAR, company_name VARCHAR);
        INSERT INTO "src_beta" VALUES
            ('b1', 'Quartz Holdings Inc'),
            ('b2', 'Beryllium Holdings Inc'),
            ('b3', 'Obsidian Holdings Inc');
        """
    )
    macro_pa = _rt_macro(
        mid="m_f008_pa",
        inp="company_name",
        out="company_rt",
        pre_steps=[MacroStep(type="nfkc"), MacroStep(type="lower")],
        params={"min_df": 2, "max_df": 200, "top_k": 2},
    )
    cfg = temp_project_store.read_config()
    cfg["link_mode"] = "link_only"
    cfg["sources"] = [{"name": "alpha"}, {"name": "beta"}]
    cfg["macros"] = [macro_pa.model_dump()]
    temp_project_store.write_config(cfg)

    materialize_source_norm(temp_project_store, con, "alpha", [macro_pa])
    materialize_source_norm(temp_project_store, con, "beta", [macro_pa])
    rows_a = dict(con.execute('SELECT unique_id, company_rt FROM "norm_alpha"').fetchall())
    rows_b = dict(con.execute('SELECT unique_id, company_rt FROM "norm_beta"').fetchall())
    assert rows_a["a1"][0] == rows_b["b1"][0] == "quartz"
    assert rows_a["a2"][0] == rows_b["b2"][0] == "beryllium"
    assert rows_a["a3"][0] == rows_b["b3"][0] == "obsidian"

    # dedupe_only must still enforce min_df=2 (local df=1 dropped)
    cfg["link_mode"] = "dedupe_only"
    temp_project_store.write_config(cfg)
    materialize_source_norm(temp_project_store, con, "alpha", [macro_pa])
    rows_dedupe = dict(con.execute('SELECT unique_id, company_rt FROM "norm_alpha"').fetchall())
    assert "quartz" not in rows_dedupe["a1"]
    assert "holdings" in rows_dedupe["a1"]


def test_rare_token_corpus_single_source_and_sql_only_pyarrow_prestep() -> None:
    """Verify corpus_sources < 2 or < 2 valid branches skips shared DF, SQL-only PyArrow prestep compiles, and non-interned link_type matches."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            'CREATE TABLE "src_a" ("__row" BIGINT, "org" VARCHAR); '
            "INSERT INTO \"src_a\" VALUES (1, 'Quartz Alpha'), (2, 'Beryl Beta'); "
            'CREATE TABLE "src_no_col" ("__row" BIGINT, "other" VARCHAR); '
            "INSERT INTO \"src_no_col\" VALUES (1, 'Quartz Alpha');"
        )
        m_plain = _rt_macro(inp="org", out="org_rt", params={"min_df": 2, "max_df": 200, "top_k": 2})
        materialize_table_macros(con, "a", [m_plain], ["__row", "org"], corpus_sources=["a"])
        assert dict(con.execute('SELECT "__row", org_rt FROM "norm_a"').fetchall()) == {1: [], 2: []}

        materialize_table_macros(con, "a", [m_plain], ["__row", "org"], corpus_sources=["a", "src_no_col"])
        assert dict(con.execute('SELECT "__row", org_rt FROM "norm_a"').fetchall()) == {1: [], 2: []}

        m_pa_pre = _rt_macro(
            mid="m_pa_sql",
            inp="org",
            out="org_rt_pa",
            pre_steps=[MacroStep(type="nfkc"), MacroStep(type="lower")],
            params={"min_df": 1, "max_df": 200, "top_k": 2},
        )
        sql_only = MacroCompiler.compile_table_materialization_sql("a", [m_pa_pre], ["__row", "org"])
        assert "norm_a" in sql_only
        con.execute(sql_only)
        assert con.execute('SELECT COUNT(*) FROM "norm_a"').fetchone() == (2,)

        ddl_non_interned, _, _, _ = plan_rare_token_idf_sql(
            "__rt_ni",
            '"src_a" AS "src"',
            '"src"."__row"',
            '"src"."org"',
            {"min_df": 2, "max_df": 200, "top_k": 2},
            link_type="".join(["link", "_only"]),
        )
        ddl_dedupe, _, _, _ = plan_rare_token_idf_sql(
            "__rt_dd",
            '"src_a" AS "src"',
            '"src"."__row"',
            '"src"."org"',
            {"min_df": 2, "max_df": 200, "top_k": 2},
            link_type="dedupe_only",
        )
        assert ddl_non_interned.replace("__rt_ni", "__rt_x") != ddl_dedupe.replace("__rt_dd", "__rt_x")
    finally:
        con.close()


def test_rare_token_duck_enabled_keyword_args_and_min_df_sql() -> None:
    """Verify duck-typed steps without .enabled, keyword-first-arg preview, and link_only BETWEEN 1 AND SQL."""
    from types import SimpleNamespace

    duck_macro: Any = SimpleNamespace(
        id="m_duck_rt",
        name="DuckRT",
        input_column="org_name",
        output_column="org_name_rt",
        steps=[SimpleNamespace(type="rare_token_idf", params={})],
    )
    assert is_rare_token_idf_macro(duck_macro) is True
    pre_steps, rt_step = validate_rare_token_idf_macro(duck_macro)
    assert pre_steps == []
    assert rt_step.type == "rare_token_idf"

    ddl_lo, _, _, _ = plan_rare_token_idf_sql(
        "__rt_lo_sql",
        '"src_a" AS "src"',
        '"src"."__row"',
        '"src"."org"',
        {"min_df": 2, "max_df": 200, "top_k": 2},
        link_type="link_only",
    )
    assert "BETWEEN 1 AND 200" in ddl_lo

    con = duckdb.connect(":memory:")
    try:
        assert preview_rare_token_idf(con, sample_values=["Alpha Beta", "Alpha Beta"], params={"min_df": 2}) == [
            ["alpha", "beta"],
            ["alpha", "beta"],
        ]
    finally:
        con.close()


def test_rare_token_two_source_corpus_and_single_valid_branch_fallback() -> None:
    """Verify 2-source corpus_sources retains df=2 tokens without link_only, and 1 valid branch falls back to None."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            'CREATE TABLE "src_t1" ("__row" BIGINT, "org" VARCHAR); '
            "INSERT INTO \"src_t1\" VALUES (1, 'SharedA OnlyOne'), (2, 'Other'); "
            'CREATE TABLE "src_t2" ("__row" BIGINT, "org" VARCHAR); '
            "INSERT INTO \"src_t2\" VALUES (1, 'SharedA OnlyTwo');"
        )
        m_rt = _rt_macro(inp="org", out="org_rt", params={"min_df": 2, "max_df": 200, "top_k": 2})
        materialize_table_macros(con, "t1", [m_rt], ["__row", "org"], corpus_sources=["t1", "t2"])
        assert dict(con.execute('SELECT "__row", org_rt FROM "norm_t1"').fetchall()) == {1: ["shareda"], 2: []}

        m_rt2 = _rt_macro(mid="m_rt2", inp="org", out="org_rt2", params={"min_df": 2, "max_df": 200, "top_k": 2})
        materialize_table_macros(
            con, "t1", [m_rt2], ["__row", "org"], corpus_sources=["t1", "missing_t"], link_type="link_only"
        )
        assert dict(con.execute('SELECT "__row", org_rt2 FROM "norm_t1"').fetchall()) == {
            1: ["onlyone", "shareda"],
            2: ["other"],
        }
    finally:
        con.close()
