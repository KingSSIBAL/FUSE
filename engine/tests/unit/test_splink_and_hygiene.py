"""Codebase hygiene, Splink quarantine, network-ban, and sqlglot AST SQL safety checks (C-05, C-06, C-07, NFR-S1, NFR-P6, V4)."""

from __future__ import annotations

import dataclasses
import decimal
import importlib.util
import json
import math
import subprocess
import sys
import uuid
from datetime import UTC, date, datetime, time
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import splink.comparison_library as cl
import sqlglot
from fastapi.testclient import TestClient
from pydantic import ValidationError
from splink import DuckDBAPI
from sqlglot import exp

import fused_engine.sqlutil as su
from fused_engine.api.responses import CustomORJSONResponse, custom_orjson_default
from fused_engine.app import create_app
from fused_engine.blocking import validate_blocking_sql
from fused_engine.ingest import IngestReaderError
from fused_engine.normalize import DISTINCT_EVAL_OPS, NON_SPILLABLE_FUNCS, MacroCompiler
from fused_engine.schemas import ChartResponse, MacroDefinition, MacroStep, ProblemDetails, TablePreviewResponse

if TYPE_CHECKING:
    from httpx import AsyncClient
from fused_engine.splink_layer import _compat as _c
from fused_engine.splink_layer.cluster import cluster_active_nodes_standalone, cluster_single_best_links_standalone
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.settings import compile_settings_dict
from fused_engine.sqlutil import escape_identifier, format_mapped_select_cols, project_select_sql
from fused_engine.storage.models import Label, LabelSet
from fused_engine.storage.store import ProjectStore
from fused_engine.training import _load_retrain_state, _register_labels_table

_REPO_ROOT = Path(__file__).resolve().parents[3]
_ENGINE_ROOT = _REPO_ROOT / "engine"
_SRC_ROOT = _ENGINE_ROOT / "src" / "fused_engine"


def _load_tool_module(name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, _REPO_ROOT / "tools" / filename)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ruff_stdin_codes(rel_path: str, src: str) -> set[str]:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--config",
            str(_ENGINE_ROOT / "pyproject.toml"),
            "--output-format",
            "json",
            "--stdin-filename",
            f"src/fused_engine/{rel_path}",
            "-",
        ],
        input=src,
        text=True,
        capture_output=True,
        cwd=str(_ENGINE_ROOT),
        check=False,
    )
    return {item["code"] for item in json.loads(proc.stdout or "[]")}


def test_pandas_numpy_network_and_architecture_quarantine(tmp_path: Path) -> None:
    """Enforce NFR-P6/C-05/splink.internals via .importlinter and NFR-S1 network bans via ruff TID251/F403."""
    pkg = tmp_path / "fused_engine"
    pkg.mkdir()
    for mod in (
        "__init__",
        "__main__",
        "app",
        "api",
        "jobs",
        "export",
        "review",
        "predict",
        "cluster",
        "normalize",
        "ingest",
        "profile",
        "libraries",
        "blocking",
        "comparisons",
        "training",
        "presets",
        "splink_layer",
        "storage",
        "governor",
        "schemas",
        "cache",
        "sqlutil",
        "errors",
        "logging",
    ):
        (pkg / f"{mod}.py").write_text("", encoding="utf-8")
    (pkg / "blocking.py").write_text(
        "import pandas\nimport fused_engine.api\nimport splink.internals\n", encoding="utf-8"
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from importlinter.cli import lint_imports; sys.exit(lint_imports(config_filename=sys.argv[1], no_cache=True, no_logo=True))",
            str(_ENGINE_ROOT / ".importlinter"),
        ],
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "Strict layered architecture (C-05) BROKEN" in proc.stdout
    assert "Quarantine splink.internals to splink_layer._compat BROKEN" in proc.stdout
    assert "Banned runtime packages (NFR-P6, C-05) BROKEN" in proc.stdout

    assert _ruff_stdin_codes("logging.py", (_SRC_ROOT / "logging.py").read_text(encoding="utf-8")) == set()
    assert "F403" in _ruff_stdin_codes("other.py", 'from urllib.request import *\nurlopen("http://127.0.0.1:8000")\n')
    for snippet in (
        'import urllib.request\nurllib.request.urlopen("https://example.com")\n',
        'import urllib.request\nurllib.request.urlretrieve("https://example.com", "x")\n',
        'import urllib.request\nurllib.request.Request("https://example.com")\n',
        "import requests\n_ = requests\n",
        "import httpx\n_ = httpx\n",
        "import aiohttp\n_ = aiohttp\n",
        "import splink_datasets\n_ = splink_datasets\n",
        "from splink import splink_datasets\n_ = splink_datasets\n",
        "import plotly\n_ = plotly\n",
    ):
        assert "TID251" in _ruff_stdin_codes("other.py", snippet), snippet


def test_duckdb_offline_extensions_and_v4_relation_registration(tmp_path: Path) -> None:
    """Enforce NFR-S1 offline DuckDB settings (including allow_community_extensions=false post-load) and V4 relation registration."""
    with ProjectStore.open_project(tmp_path / "offline_proj") as store:
        con = store.get_duckdb_connection()
        flags = dict(
            con.execute(
                "SELECT name, value FROM duckdb_settings() WHERE name IN ('autoinstall_known_extensions', 'autoload_known_extensions', 'allow_community_extensions')"
            ).fetchall()
        )
        assert flags.get("autoinstall_known_extensions") == "false"
        assert flags.get("autoload_known_extensions") == "false"
        assert flags.get("allow_community_extensions") == "false"

        src_pq = store.sources_dir / "people.parquet"
        pq.write_table(pa.table({"unique_id": [1, 2], "first_name": ["Ada", "Bob"]}), src_pq)
        store.hydrate_views(con)

        registered_inputs: list[object] = []
        orig_register = DuckDBAPI.register

        def _spy_register(self_api: DuckDBAPI, table: object, *args: object, **kwargs: object) -> Any:
            registered_inputs.append(table)
            return orig_register(self_api, table, *args, **kwargs)  # type: ignore[arg-type]

        settings_dict = compile_settings_dict(
            {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("first_name")]}
        )
        with patch.object(DuckDBAPI, "register", _spy_register):
            linker = create_splink_linker(con, "src_people", settings_dict)
            _ = linker.inference.predict()
        assert len(registered_inputs) >= 1
        assert all(isinstance(item, (duckdb.DuckDBPyRelation, pa.Table)) for item in registered_inputs)
        assert not any(isinstance(item, (str, Path)) for item in registered_inputs)

        with store.uow() as sess:
            sess.add(LabelSet(id="ls_v4", name="V4", kind="human"))
            sess.flush()
            sess.add(
                Label(
                    id="l_v4",
                    label_set_id="ls_v4",
                    uid_l="1",
                    src_l="people",
                    uid_r="2",
                    src_r="people",
                    clerical_match_score=1.0,
                    reviewer="qa",
                    queue_source="manual",
                )
            )

        con_reg_calls: list[object] = []
        orig_con_register = con.register

        class _ConSpy:
            def register(self, view_name: str, python_object: object) -> Any:
                con_reg_calls.append(python_object)
                return orig_con_register(view_name, python_object)

            def __getattr__(self, attr: str) -> Any:
                return getattr(con, attr)

        lbl_rows, _, _, _ = _load_retrain_state(store, "ls_v4")
        lbl_tbl = _register_labels_table(_ConSpy(), {"people": "src_people"}, {}, None, "ls_v4", lbl_rows)
        assert con.execute(f"SELECT COUNT(*) FROM {escape_identifier(lbl_tbl)}").fetchone() == (1,)
        assert len(con_reg_calls) >= 1
        assert all(isinstance(obj, pa.Table) for obj in con_reg_calls)


def _select_has_star(select_node: exp.Select) -> bool:
    return any(
        isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star))
        for e in select_node.expressions
    )


def test_c06_dynamic_identifier_quoting_and_c07_compiled_sql_ast_checks(tmp_path: Path) -> None:
    """Enforce C-06 sqlglot identify=True quoting and C-07 explicit projections via sqlglot AST checks on compiled SQL outputs."""
    escaped = escape_identifier('weird "col"; DROP TABLE x')
    assert escaped == '"weird ""col""; DROP TABLE x"'
    parsed_ident = sqlglot.parse_one(f"SELECT {escaped}", read="duckdb").expressions[0]
    assert isinstance(parsed_ident, exp.Column)
    assert parsed_ident.this.args.get("quoted") is True

    mapped = format_mapped_select_cols(["id", "raw col"], {"raw col": "clean col"})
    mapped_ast = sqlglot.parse_one(f"SELECT {', '.join(mapped)} FROM t", read="duckdb")
    assert isinstance(mapped_ast, exp.Select)
    assert not _select_has_star(mapped_ast)
    assert all(ident.args.get("quoted") is True for ident in mapped_ast.expressions[0].find_all(exp.Identifier))

    with ProjectStore.open_project(tmp_path / "c07_proj") as store:
        con = store.get_duckdb_connection()
        pq.write_table(pa.table({"unique_id": [1, 2], "raw_name": ["Alice", "Bob"]}), store.sources_dir / "crm.parquet")
        pq.write_table(pa.table({"cluster_id": ["c1"], "unique_id": [1]}), store.cache_dir / "clusters_v1.parquet")
        store.hydrate_views(con)

        proj_sql = project_select_sql(con, "src_crm", alias="c")
        proj_ast = sqlglot.parse_one(proj_sql, read="duckdb")
        assert isinstance(proj_ast, exp.Select)
        assert not _select_has_star(proj_ast)
        assert [col.name for col in proj_ast.expressions] == ["__row", "unique_id", "raw_name"]

        macro = MacroDefinition(
            id="m_c07",
            name="Norm",
            input_column="raw_name",
            output_column="clean_name",
            steps=[MacroStep(type="soundex")],
        )
        norm_sql = MacroCompiler.compile_table_materialization_sql("crm", [macro], ["__row", "unique_id", "raw_name"])
        for stmt in sqlglot.parse(norm_sql, read="duckdb"):
            if stmt is not None:
                assert not any(_select_has_star(sel) for sel in stmt.find_all(exp.Select))

        view_ddls = con.execute(
            "SELECT view_name, sql FROM duckdb_views() WHERE schema_name = 'main' AND NOT internal"
        ).fetchall()
        assert len(view_ddls) >= 2
        for view_name, ddl in view_ddls:
            create_ast = sqlglot.parse_one(str(ddl), read="duckdb")
            assert isinstance(create_ast, exp.Create)
            sel_ast = create_ast.expression
            assert isinstance(sel_ast, exp.Select)
            assert not sel_ast.args.get("joins"), f"Hydrated view {view_name} must not join tables"
            from_clause = sel_ast.args.get("from_") or sel_ast.args.get("from")
            assert isinstance(from_clause, exp.From)
            assert isinstance(from_clause.this, exp.Table)
            assert isinstance(from_clause.this.this, exp.ReadParquet)


def test_non_spillable_sql_operator_ban_outside_distinct_values() -> None:
    """Enforce ban on non-spillable aggregate/list operators in blocking rules and ensure heavy ops route via @distinct_values."""
    for non_spillable_rule in (
        "array_agg(l.a) = array_agg(r.a)",
        "list(l.a) = list(r.a)",
        "string_agg(l.a, ',') = string_agg(r.a, ',')",
    ):
        with pytest.raises(ValueError, match="forbidden in blocking rules"):
            validate_blocking_sql(non_spillable_rule)

    assert NON_SPILLABLE_FUNCS
    assert {"double_metaphone", "soundex", "token_sort", "phone_e164"} <= set(DISTINCT_EVAL_OPS)
    macro = MacroDefinition(
        id="m1",
        name="Phonetic",
        input_column="name",
        output_column="name_dm",
        steps=[MacroStep(type="double_metaphone")],
    )
    compiled = MacroCompiler.compile_table_materialization_sql(
        "cust", [macro], ["__row", "name"], distinct_ratios={"name": 0.9}
    )
    assert compiled
    assert "__dict_" in compiled


def test_resolve_pair_id_col_priority_tiers() -> None:
    """Verify resolve_pair_id_col priority tiers across preferred_uid, unique_id/id/uid, *_id, pk/key, join_key, and fallback."""
    assert (
        su.resolve_pair_id_col(["Unique_ID_L", "Custom_UID_L", "Custom_UID_R"], "l", preferred_uid="custom_uid")
        == "Custom_UID_L"
    )
    assert su.resolve_pair_id_col(["uid_r", "id_r", "unique_id_r"], "r") == "unique_id_r"
    assert su.resolve_pair_id_col(["uid_l", "id_l"], "l") == "id_l"
    assert su.resolve_pair_id_col(["uid_l", "person_id_l", "person_id_r"], "l") == "uid_l"
    cols_c = [
        "gamma_person_id_l",
        "gamma_person_id_r",
        "tf_rec_id_l",
        "tf_rec_id_r",
        "unpaired_id_l",
        "Person_ID_L",
        "Person_ID_R",
        "pk_l",
        "pk_r",
    ]
    assert su.resolve_pair_id_col(cols_c, "r") == "Person_ID_R"
    assert su.resolve_pair_id_col(["mid_l", "mid_r", "valid_l", "valid_r", "pk_l", "pk_r"], "l") == "pk_l"
    assert su.resolve_pair_id_col(["mid_l", "mid_r", "valid_l", "valid_r", "key_l", "key_r"], "r") == "key_r"
    assert (
        su.resolve_pair_id_col(["mid_l", "mid_r", "valid_l", "valid_r", "join_key_l", "join_key_r"], "l")
        == "join_key_l"
    )
    assert su.resolve_pair_id_col(["join_key_l", "join_key_r", "pk_l", "pk_r"], "l") == "pk_l"
    assert su.resolve_pair_id_col(["join_key_r", "key_l", "key_r"], "r") == "key_r"
    assert su.resolve_pair_id_col(["join_key_l", "other_l", "other_r"], "l") == "join_key_l"
    assert (
        su.resolve_pair_id_col(["source_dataset_l", "source_dataset_r", "mw_x_l", "mw_x_r", "rec_l", "rec_r"], "l")
        == "rec_l"
    )
    assert su.resolve_pair_id_col(["unpaired_l"], "l", default="fallback_l") == "fallback_l"


def test_resolve_unique_id_col_cfg_and_resolve_input_tables() -> None:
    """Verify resolve_unique_id_col cfg/fallback behavior and resolve_input_tables link_mode handling."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE src_people (person_id INT, unique_id INT, name VARCHAR); CREATE TABLE src_b (unique_id INT, cust_id INT)"
        )
        assert su.resolve_unique_id_col(con, "src_people") == "unique_id"
        cfg_alias = {
            "sources": [{"name": "cust", "alias": "people", "unique_id_col": "person_id"}],
            "unique_id_column_name": "name",
        }
        assert su.resolve_unique_id_col(con, "src_people", cfg_alias) == "person_id"
        cfg_agree = {
            "sources": [
                {"name": "other1", "unique_id_col": "person_id"},
                {"name": "other2", "unique_id_col": "person_id"},
            ]
        }
        assert su.resolve_unique_id_col(con, "src_people", cfg_agree) == "person_id"
        cfg_partial = {"sources": [{"name": "src_a", "unique_id_col": "cust_id"}, {"name": "src_b"}]}
        assert su.resolve_unique_id_col(con, "src_b", cfg_partial) == "unique_id"
        assert (
            su.resolve_unique_id_col(
                con, "src_people", {"sources": [{"name": "a", "unique_id_col": "person_id"}, {"name": "b"}]}
            )
            == "unique_id"
        )
        cfg_disagree = {
            "sources": [{"name": "a", "unique_id_col": "person_id"}, {"name": "b", "unique_id_col": "name"}],
            "unique_id_column_name": "person_id",
        }
        assert su.resolve_unique_id_col(con, "src_people", cfg_disagree) == "person_id"
        assert su.resolve_unique_id_col(con, "missing_tbl", {"unique_id_column_name": "person_id"}) == "person_id"
        assert su.resolve_unique_id_col(con, "missing_tbl") == "unique_id"

        con.execute("CREATE TABLE src_lm_a (unique_id INT); CREATE TABLE src_lm_b (unique_id INT)")
        assert su.resolve_link_type({"link_mode": " DEDUPE "}, 2) == "dedupe_only"
        assert su.resolve_link_type({"link_mode": " LINK "}, 2) == "link_only"
        assert su.resolve_link_type({"link_mode": " LINK_DEDUPE "}, 2) == "link_and_dedupe"
        assert su.resolve_link_type({"link_mode": "link_dedupe"}, 1) == "dedupe_only"
        srcs = [{"name": "lm_a"}, {"name": "lm_b"}]
        assert su.resolve_input_tables(con, {"link_mode": " DEDUPE ", "sources": srcs}) == {"lm_a": "src_lm_a"}
        assert su.resolve_input_tables(con, {"link_mode": " dedupe_only ", "sources": srcs}) == {"lm_a": "src_lm_a"}
        assert su.resolve_input_tables(con, {"link_mode": " LINK_DEDUPE ", "sources": srcs}) == {
            "lm_a": "src_lm_a",
            "lm_b": "src_lm_b",
        }
    finally:
        con.close()

    con_fb = duckdb.connect(":memory:")
    try:
        con_fb.execute(
            "CREATE TABLE norm_alpha (unique_id INT); CREATE TABLE src_alpha (unique_id INT); CREATE TABLE src_beta (unique_id INT)"
        )
        assert su.resolve_input_tables(con_fb, {"link_mode": "link_and_dedupe"}) == {
            "alpha": "src_alpha",
            "beta": "src_beta",
        }
        assert su.resolve_input_tables(con_fb, {"link_mode": "dedupe_only"}) == {"alpha": "norm_alpha"}
        con_fb.execute("CREATE TABLE norm_beta (unique_id INT)")
        assert su.resolve_input_tables(con_fb, {"link_mode": "link_only"}) == {
            "alpha": "norm_alpha",
            "beta": "norm_beta",
        }
    finally:
        con_fb.close()


@dataclasses.dataclass
class _BigIntBox:
    pair_id: int
    ok: bool


def test_custom_orjson_response_coercion_and_fallbacks(tmp_path: Path) -> None:
    """Verify CustomORJSONResponse >53-bit int stringification, custom_orjson_default fallbacks, and TypeError propagation."""
    uid = uuid.UUID("018f3a3e-48a1-7b00-84cf-61ad359b38a0")
    huge = (1 << 53) + 42
    macro = MacroDefinition(id="m_json", name="J", input_column="a", output_column="b", steps=[MacroStep(type="trim")])
    v2_dump_obj = SimpleNamespace(model_dump=lambda **_kw: {"v2": huge})
    slot_obj = SimpleNamespace(tag="slot_val")

    class _PydanticV1Only:
        __slots__ = ()

        def dict(self) -> dict[str, int]:
            return {"legacy": 1}

    rendered = CustomORJSONResponse(
        content={
            "uid": uid,
            "path": tmp_path / "x.parquet",
            "dec": decimal.Decimal("12.5"),
            "set_v": frozenset({"only"}),
            "raw_b": b"hello",
            "dt": datetime(2026, 1, 1, tzinfo=UTC),
            "model": macro,
            "v2_dump": v2_dump_obj,
            "slot": slot_obj,
            "box": _BigIntBox(pair_id=huge, ok=True),
            "tup": (huge, 7, False),
        }
    )
    decoded = json.loads(bytes(rendered.body))
    assert decoded["uid"] == str(uid)
    assert decoded["dec"] == pytest.approx(12.5)
    assert decoded["set_v"] == ["only"]
    assert decoded["raw_b"] == "hello"
    assert decoded["model"]["id"] == "m_json"
    assert decoded["v2_dump"] == {"v2": str(huge)}
    with pytest.raises(TypeError, match="not JSON serializable"):
        custom_orjson_default(_PydanticV1Only())
    assert decoded["slot"] == {"tag": "slot_val"}
    assert decoded["box"] == {"pair_id": str(huge), "ok": True}
    assert decoded["tup"] == [str(huge), 7, False]

    with pytest.raises(TypeError, match="not JSON serializable"):
        custom_orjson_default(object())
    with pytest.raises(TypeError, match="not JSON serializable"):
        CustomORJSONResponse(content={"bad": object()})


def test_custom_orjson_response_pydantic_core_edge_cases() -> None:
    """Verify CustomORJSONResponse handles mixed string+int lists, Decimal NaN, invalid UTF-8, huge ints, and TypeError without orjson."""
    huge = (1 << 53) + 99
    payload: dict[str, Any] = {
        "mixed": ["alpha", 1, huge, ["beta", -huge, True, None]],
        "dec_ok": decimal.Decimal("12.5"),
        "dec_nan": decimal.Decimal("NaN"),
        "dec_inf": decimal.Decimal("Infinity"),
        "bad_utf8": b"ok_\xff_end",
        "bad_utf8_key": {b"k_\xfe": ["x", 7]},
    }
    raw = CustomORJSONResponse(content=payload).body
    decoded = json.loads(bytes(raw))
    assert decoded["mixed"] == ["alpha", 1, str(huge), ["beta", str(-huge), True, None]]
    assert decoded["dec_ok"] == pytest.approx(12.5)
    assert decoded["dec_nan"] is None
    assert decoded["dec_inf"] is None
    assert decoded["bad_utf8"] == "ok_\ufffd_end"
    assert decoded["bad_utf8_key"] == {"k_\ufffd": ["x", 7]}
    with pytest.raises(TypeError, match="not JSON serializable"):
        CustomORJSONResponse(content={"nested": [1, object()]})


def test_json_scalar_coercion_and_request_nan_rejection() -> None:
    """Response/event DTOs coerce non-finite and non-JSON scalars while MacroStep rejects NaN."""
    uid = uuid.UUID("12345678-1234-5678-1234-567812345678")
    dt = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    d = date(2026, 1, 2)
    t = time(3, 4, 5)
    payload: dict[str, Any] = {
        "nan_f": float("nan"),
        "inf_f": float("inf"),
        "nan_d": decimal.Decimal("NaN"),
        "num_d": decimal.Decimal("2.5"),
        "raw_b": b"bytes",
        "items_s": {"set_item"},
        "uid": uid,
        "path": Path("a/b"),
        "dt": dt,
        "d": d,
        "t": t,
        "item_val": SimpleNamespace(item=lambda: decimal.Decimal("3.5")),
        "nan_item": SimpleNamespace(item=lambda: float("nan")),
    }
    expected = {
        "nan_f": None,
        "inf_f": None,
        "nan_d": None,
        "num_d": 2.5,
        "raw_b": "bytes",
        "items_s": ["set_item"],
        "uid": str(uid),
        "path": str(Path("a/b")),
        "dt": dt.isoformat(),
        "d": d.isoformat(),
        "t": t.isoformat(),
        "item_val": 3.5,
        "nan_item": None,
    }
    chart = ChartResponse(kind="test", spec=payload)
    preview = TablePreviewResponse(table_name="tbl", columns=list(payload), rows=[payload], total_rows=1)
    problem = ProblemDetails(title="err", status=400, context=payload)
    assert chart.spec == expected
    assert preview.rows == [expected]
    assert problem.context == expected
    assert chart.model_dump_json()
    assert preview.model_dump_json()
    assert problem.model_dump_json()
    with pytest.raises(ValidationError):
        MacroStep(type="trim", params={"bad": float("nan")})


@pytest.mark.asyncio
async def test_get_project_config_preserves_blocking_variants_and_reads_config_once(
    client: AsyncClient, temp_project_store: ProjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET /api/v1/projects/config normalizes string/sql blocking rules, skips invalid drafts, and reads config once."""
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "blocking": ["l.first_name = r.first_name", {"id": "custom_sql", "sql": "l.surname = r.surname"}, {}],
        }
    )
    read_calls = 0
    orig_read = temp_project_store.read_config

    def counted_read() -> dict[str, Any]:
        nonlocal read_calls
        read_calls += 1
        return orig_read()

    monkeypatch.setattr(temp_project_store, "read_config", counted_read)
    resp = await client.get("/api/v1/projects/config")
    assert resp.status_code == 200
    assert read_calls == 1
    assert [(r["id"], r["rule_sql"]) for r in resp.json()["blocking"]] == [
        ("rule_1", "l.first_name = r.first_name"),
        ("custom_sql", "l.surname = r.surname"),
    ]


def test_unhandled_exception_handler_omits_raw_pii_and_maps_ingest_error() -> None:
    """Verify generic 500 handler strips raw exception/path PII and IngestReaderError maps to 400 problem+json."""
    app = create_app(defer_warmup=False)

    @app.get("/_test/boom")
    async def _boom() -> None:
        raise RuntimeError(r"Secret failure at C:\Users\AliceCanary\secret.csv ssn=999-88-7777")

    @app.get("/_test/ingest-err")
    async def _ingest_err() -> None:
        raise IngestReaderError("Malformed reader header")

    with TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False) as test_client:
        r500 = test_client.get("/_test/boom")
        r400 = test_client.get("/_test/ingest-err")

    assert r500.status_code == 500
    assert r500.headers["content-type"].startswith("application/problem+json")
    assert r500.json()["detail"] == "An unexpected internal server error occurred."
    assert all(leak not in r500.text for leak in ("AliceCanary", "secret.csv", "999-88-7777", "Secret failure"))
    assert r400.status_code == 400
    assert r400.headers["content-type"].startswith("application/problem+json")
    assert r400.json()["code"] == "INGEST_READER_ERROR"
    assert r400.json()["detail"] == "Malformed reader header"


def test_static_splink_compat_scanner_and_repo_hygiene_tools(tmp_path: Path) -> None:
    """Verify tools/check_splink_compat.py catches invalid Splink imports, attributes, and kwargs."""
    checker = _load_tool_module("check_splink_compat", "check_splink_compat.py")
    assert checker.scan_splink_compat(_SRC_ROOT) == []
    empty_dir = tmp_path / "empty_layer"
    empty_dir.mkdir(parents=True, exist_ok=True)
    assert checker.main([str(empty_dir)]) == 0

    bad_dir = tmp_path / "synthetic_layer"
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "bad_consumer.py").write_text(
        "\n".join(
            [
                "import splink.clustering",
                "from splink import Linker, SettingsCreator, NonExistentSplinkSymbol99",
                "from splink.internals.misc import prob_to_match_weight",
                "def build() -> object:",
                "    _ = splink.clustering.NonExistentChainedAttr99",
                "    Linker.removed_method()",
                "    return SettingsCreator(nonexistent_kwarg_xyz=123)",
            ]
        ),
        encoding="utf-8",
    )
    bad_issues: list[str] = checker.scan_splink_compat(bad_dir)
    assert checker.main([str(bad_dir)]) == 1
    assert any("NonExistentSplinkSymbol99" in m for m in bad_issues)
    assert any("NonExistentChainedAttr99" in m for m in bad_issues)
    assert any("splink.Linker.removed_method" in m for m in bad_issues)
    assert any("forbidden splink.internals import" in m for m in bad_issues)
    assert any("nonexistent_kwarg_xyz" in m for m in bad_issues)


def test_cluster_standalone_table_and_sdf_leak_prevention() -> None:
    """Verify cluster_active_nodes_standalone and cluster_single_best_links_standalone do not leak Splink tables or DataFrames."""
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE n (unique_id INT); INSERT INTO n VALUES (1), (2), (3)")
        con.execute("CREATE TABLE e (unique_id_l INT, unique_id_r INT); INSERT INTO e VALUES (1, 2)")

        orig_drop_sdfs = _c.drop_sdfs
        drop_calls: list[Any] = []

        def tracking_drop_sdfs(*sdfs: Any, **kw: Any) -> None:
            drop_calls.append(sdfs)
            orig_drop_sdfs(*sdfs, **kw)

        with patch.object(_c, "drop_sdfs", side_effect=tracking_drop_sdfs):
            cluster_active_nodes_standalone(
                con, active_nodes_table="n", active_edges_table="e", output_table_name="c_out"
            )

        assert len(drop_calls) >= 1
        active_tbls = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
        assert not any(t.startswith(("__splink__", "_fused_active_")) for t in active_tbls)

        con.execute(
            "CREATE TABLE tn (unique_id VARCHAR, source_dataset VARCHAR); INSERT INTO tn VALUES ('n1', 's1'), ('n2', 's1'), ('n3', 's2')"
        )
        con.execute(
            "CREATE TABLE te (unique_id_l VARCHAR, unique_id_r VARCHAR, source_dataset_l VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE); INSERT INTO te VALUES ('n1', 'n2', 's1', 's1', 5.0)"
        )

        drop_calls.clear()
        with patch.object(_c, "drop_sdfs", side_effect=tracking_drop_sdfs):
            cluster_single_best_links_standalone(con, "tn", "te", "sbl_out", ties_method="drop")

        assert len(drop_calls) >= 1
        sbl_tbls = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
        assert not any(t.startswith(("__splink__", "_fused_sbl_")) for t in sbl_tbls)
    finally:
        con.close()


def test_drop_created_tables_unwraps_raw_duckdb_cursor() -> None:
    """Verify _compat.drop_created_tables executes DROP statements on con._raw without raising Catalog Error on wrapper cursors."""
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE raw_src (unique_id INT, fn VARCHAR); INSERT INTO raw_src VALUES (1, 'Alice');")
        wrapper_errors: list[Exception] = []

        class _StrictWrapperCursor:
            def __init__(self, raw: duckdb.DuckDBPyConnection) -> None:
                self._raw = raw

            def execute(self, sql: str, params: Any = None) -> Any:
                try:
                    return self._raw.execute(sql, params) if params is not None else self._raw.execute(sql)
                except Exception as exc:
                    wrapper_errors.append(exc)
                    raise

            def table(self, name: str) -> duckdb.DuckDBPyRelation:
                return self._raw.table(name)

        wrapped: Any = _StrictWrapperCursor(con)
        lnk = create_splink_linker(
            wrapped,
            "raw_src",
            {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]},
            validate_settings=False,
        )
        _c.drop_created_tables(wrapped, lnk)

        assert wrapper_errors == []
        remaining = [
            r[0]
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%'"
            ).fetchall()
        ]
        assert remaining == []
    finally:
        con.close()


def test_splink_compat_fallback_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover _compat.py fallback branches: linker_link_type, clamping, resource fallback, carried samples, and blocked_id_pairs eviction."""
    assert _c.verify_splink_compat()["compatible"] is True

    # linker_link_type fallback to _settings_obj._link_type
    stub_lt = SimpleNamespace(_settings_obj=SimpleNamespace(_link_type="link_only"))
    assert _c.linker_link_type(stub_lt) == "link_only"
    assert _c.linker_link_type(SimpleNamespace(), default="dedupe_only") == "dedupe_only"

    # clone_linker_with_settings with empty _input_tables_dict returns linker unchanged
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE c_t (unique_id INT, fn VARCHAR); INSERT INTO c_t VALUES (1, 'A');")
        lnk = create_splink_linker(
            con, "c_t", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
        )
        with monkeypatch.context() as mp:
            mp.setattr(lnk, "_input_tables_dict", {})
            assert _c.clone_linker_with_settings(lnk, link_type="link_only") is lnk
    finally:
        con.close()

    # sync_trained_linker_params clamps m/u into [1e-6, 1 - 1e-6]
    clamped = _c._clamped_comparisons_json(
        [
            "bad",
            {
                "output_column_name": "fn",
                "comparison_levels": [{"sql_condition": "ELSE", "m_probability": 0.0, "u_probability": 1.0}],
            },
        ]
    )
    assert clamped[0]["comparison_levels"][0]["m_probability"] == pytest.approx(1e-6)
    assert clamped[0]["comparison_levels"][0]["u_probability"] == pytest.approx(1.0 - 1e-6)

    # read_splink_labelling_resource fallback to importlib.resources when _slt.read_resource is unavailable
    import splink.internals.labelling_tool as slt_mod

    with monkeypatch.context() as mp:
        mp.setattr(slt_mod, "read_resource", None, raising=False)
        assert "d3" in _c.read_splink_labelling_resource("d3.js").lower()
        assert len(_c.read_splink_labelling_resource("stdlib.js")) > 100
        with pytest.raises(FileNotFoundError):
            _c.read_splink_labelling_resource("missing_asset.js")

    # _finite_prob_list, get_carried_em_samples on unhashable key, and drop_sdfs evicting __splink__blocked_id_pairs
    assert _c._finite_prob_list("not_a_list") == []
    assert _c.get_carried_em_samples([]) == {}
    dropped_bp: list[bool] = []
    evict_stub = SimpleNamespace(
        _intermediate_table_cache={
            "__splink__blocked_id_pairs": SimpleNamespace(
                drop_table_from_database_and_remove_from_cache=lambda: dropped_bp.append(True)
            )
        }
    )
    _c.drop_sdfs(evict_linker=evict_stub)
    assert dropped_bp == [True]


class _AlwaysEqStub:
    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)

    def __eq__(self, _other: object) -> bool:
        return True


def test_compat_link_type_comparisons_and_prior_edges() -> None:
    """Kill _compat.py link_type, has_comparisons, and prior clamp/default mutants."""
    lt_empty = SimpleNamespace(
        misc=SimpleNamespace(save_model_to_json=lambda: {"link_type": ""}),
        _settings_obj=SimpleNamespace(_link_type="dedupe_only"),
    )
    assert _c.linker_link_type(lt_empty) == "dedupe_only"
    lt_nonstr = SimpleNamespace(
        misc=SimpleNamespace(save_model_to_json=lambda: {"link_type": 123}),
        _settings_obj=SimpleNamespace(_link_type=""),
    )
    assert _c.linker_link_type(lt_nonstr, default="fallback") == "fallback"

    assert _c.linker_has_comparisons(SimpleNamespace(_settings_obj=SimpleNamespace(comparisons=[]))) is False
    assert _c.linker_has_comparisons(SimpleNamespace(_settings_obj=SimpleNamespace(comparisons=[object()]))) is True
    assert (
        _c.linker_has_comparisons(SimpleNamespace(misc=SimpleNamespace(save_model_to_json=lambda: {"comparisons": []})))
        is False
    )
    assert (
        _c.linker_has_comparisons(
            SimpleNamespace(misc=SimpleNamespace(save_model_to_json=lambda: {"comparisons": [{}]}))
        )
        is True
    )
    assert _c.linker_has_comparisons(SimpleNamespace()) is True

    mw_def, p_def = _c.linker_prior_mw_mp(SimpleNamespace())
    assert p_def == pytest.approx(0.0001, rel=0, abs=1e-12)
    assert mw_def == pytest.approx(math.log2(0.0001 / (1.0 - 0.0001)), rel=0, abs=1e-12)
    hi_stub = SimpleNamespace(
        misc=SimpleNamespace(save_model_to_json=lambda: {"probability_two_random_records_match": 2.0})
    )
    mw_hi, p_hi = _c.linker_prior_mw_mp(hi_stub)
    assert p_hi == pytest.approx(1.0 - 1e-9, rel=0, abs=1e-15)
    assert mw_hi == pytest.approx(math.log2(p_hi / (1.0 - p_hi)), rel=0, abs=1e-12)


def test_compat_tf_copy_clone_and_sync_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill _compat.py _copy_tf_cache_entries, clone_linker_with_settings, and sync_trained_linker_params mutants."""
    import splink as splink_pkg

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE t_a (unique_id INT, fn VARCHAR); INSERT INTO t_a VALUES (1, 'A');")
        con.execute("CREATE TABLE t_b (unique_id INT, fn VARCHAR); INSERT INTO t_b VALUES (2, 'B');")
        lnk1 = create_splink_linker(
            con, "t_a", {"link_type": "dedupe_only", "comparisons": [cl.ExactMatch("fn")]}, validate_settings=False
        )
        same_lt = "".join(["dedupe", "_only"])
        assert _c.clone_linker_with_settings(lnk1, link_type=same_lt) is lnk1

        real_sdf = next(iter(lnk1._input_tables_dict.values()))
        reg_calls: list[tuple[Any, str]] = []
        dst_stub = _AlwaysEqStub(
            table_management=SimpleNamespace(register_term_frequency_lookup=lambda v, c: reg_calls.append((v, c)))
        )
        _c._copy_tf_cache_entries(_AlwaysEqStub(_intermediate_table_cache=[]), dst_stub)
        assert reg_calls == []
        src_same = _AlwaysEqStub(
            _intermediate_table_cache={"__splink__df_tf_fn": real_sdf},
            table_management=SimpleNamespace(register_term_frequency_lookup=lambda v, c: reg_calls.append((v, c))),
        )
        _c._copy_tf_cache_entries(src_same, src_same)
        assert reg_calls == []
        src_ok = _AlwaysEqStub(
            _intermediate_table_cache={
                "__splink__df_tf_first_name": real_sdf,
                "__splink__df_tf_bad": object(),
                "__splink__other": real_sdf,
            },
            _settings_obj=SimpleNamespace(_term_frequency_columns=[SimpleNamespace(name='"first name"')]),
        )
        _c._copy_tf_cache_entries(
            src_ok, SimpleNamespace(table_management=SimpleNamespace(register_term_frequency_lookup=42))
        )
        _c._copy_tf_cache_entries(src_ok, dst_stub)
        assert reg_calls == [(real_sdf, "first name")]

        seen_init: list[tuple[Any, Any]] = []
        orig_linker = splink_pkg.Linker

        class _SpyMeta(type):
            def __instancecheck__(cls, inst: object) -> bool:
                return isinstance(inst, orig_linker)

        class _SpyLinker(metaclass=_SpyMeta):
            def __new__(cls, dfs: Any, *a: Any, **kw: Any) -> Any:
                seen_init.append((dfs, kw.get("validate_settings")))
                return orig_linker(dfs, *a, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(splink_pkg, "Linker", _SpyLinker)
            cloned1 = _c.clone_linker_with_settings(lnk1, max_iterations=3)
            assert cloned1 is not lnk1
            assert not isinstance(seen_init[-1][0], list)
            assert seen_init[-1][1] is False

            lnk2 = create_splink_linker(
                con,
                {"a": "t_a", "b": "t_b"},
                {"link_type": "link_only", "comparisons": [cl.ExactMatch("fn")]},
                validate_settings=False,
            )
            cloned2 = _c.clone_linker_with_settings(lnk2, max_iterations=4)
            assert cloned2 is not lnk2
            assert isinstance(seen_init[-1][0], list)
            assert len(seen_init[-1][0]) == 2
    finally:
        con.close()

    captured: list[dict[str, Any]] = []

    def _fake_clone(_d: Any, **kw: Any) -> str:
        captured.append(kw)
        return "CLONED"

    eq_src = _AlwaysEqStub(
        misc=SimpleNamespace(save_model_to_json=lambda: {"probability_two_random_records_match": 1.5})
    )
    eq_dst = _AlwaysEqStub()
    with monkeypatch.context() as mp:
        mp.setattr(_c, "clone_linker_with_settings", _fake_clone)
        assert _c.sync_trained_linker_params(eq_src, eq_src) is eq_src
        assert _c.sync_trained_linker_params(eq_src, eq_dst) == "CLONED"
    assert captured == [{"probability_two_random_records_match": pytest.approx(1.0 - 1e-9, rel=0, abs=1e-15)}]


def test_compat_projection_uid_id_like_tf_names_and_labelling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill _compat.py projection, uid/src, is_id_like_col, tf_column_names, register_tf, and labelling mutants."""
    stub_empty_src = SimpleNamespace(
        _settings_obj=SimpleNamespace(
            column_info_settings=SimpleNamespace(unique_id_column_name=None, source_dataset_column_name=""),
            _unique_id_column_name="uid2",
            source_dataset_column_name="src2",
        )
    )
    assert _c.blocked_label_projection_cols(stub_empty_src) == ["uid2_l", "uid2_r", "clerical_match_score", "match_key"]
    assert _c.linker_uid_and_src_cols(linker=stub_empty_src, default_src="def_s") == ("uid2", "src2")
    uid_fn: Any = _c.linker_uid_and_src_cols
    with pytest.raises(TypeError):
        uid_fn(stub_empty_src, "pos_default")

    stub_with_src = SimpleNamespace(
        _settings_obj=SimpleNamespace(
            column_info_settings=SimpleNamespace(unique_id_column_name="rec_id", source_dataset_column_name="ds")
        )
    )
    assert _c.blocked_label_projection_cols(stub_with_src) == [
        "rec_id_l",
        "rec_id_r",
        "ds_l",
        "ds_r",
        "clerical_match_score",
        "match_key",
    ]

    assert _c.is_id_like_col(col="__row") is False
    assert _c.is_id_like_col("__row", allow_row=True) is True
    assert _c.is_id_like_col("__a", allow_row=True) is False
    id_fn: Any = _c.is_id_like_col
    with pytest.raises(TypeError):
        id_fn("__row", True)

    tf_stub = SimpleNamespace(
        _settings_obj=SimpleNamespace(
            _term_frequency_columns=[
                SimpleNamespace(name='"city"'),
                SimpleNamespace(unquote=lambda: SimpleNamespace(name='"surname"')),
            ]
        )
    )
    assert _c.linker_tf_column_names(tf_stub) == ["city", "surname"]

    reg_names: list[str] = []

    def _fake_reg(rel: Any, table_name: str) -> Any:
        reg_names.append(table_name)
        return rel

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE tf_src (x VARCHAR)")
        fake_lnk = SimpleNamespace(
            _db_api=SimpleNamespace(register=_fake_reg),
            table_management=SimpleNamespace(register_term_frequency_lookup=lambda sdf, col: (sdf, col)),
        )
        _c.register_linker_tf_lookup(fake_lnk, con, "tf_src", "x")
    finally:
        con.close()
    assert len(reg_names) == 1
    assert reg_names[0].startswith("__splink__tf_")
    assert len(reg_names[0].removeprefix("__splink__tf_")) == 8

    assert _c.labelling_template_fragments() == {
        "prediction_control": "",
        "labels_textarea": "",
        "prediction_inspector": "",
        "labels_inspector": "",
    }
    both_frags = _c.labelling_template_fragments(view_in_jupyter=True, show_splink_predictions_in_interface=True)
    assert all(both_frags.values())

    import splink.internals.labelling_tool as slt_mod

    with monkeypatch.context() as mp:
        mp.setattr(slt_mod, "read_resource", None, raising=False)
        d3_txt = _c.read_splink_labelling_resource("".join(["d3", ".js"]))
        std_txt = _c.read_splink_labelling_resource("stdlib.js")
        assert d3_txt != std_txt
        assert "d3" in d3_txt.lower()
        for bad in ("a.js", "z.js"):
            with pytest.raises(FileNotFoundError):
                _c.read_splink_labelling_resource(bad)


def test_compat_prob_snapshots_table_names_and_sibling_drop() -> None:
    """Kill safe_level_probabilities, trained_prob_snapshots, splink_table_names, and drop_created_tables mutants."""
    assert _c.safe_level_probabilities(lvl={"m_probability": 0.5, "u_probability": 0.1}) == (0.5, 0.1)
    safe_fn: Any = _c.safe_level_probabilities
    with pytest.raises(TypeError):
        safe_fn({"m_probability": 0.5}, True)
    assert _c.safe_level_probabilities(SimpleNamespace(m_probability=0.4, u_probability=0.2)) == (0.4, 0.2)

    lv_m_sub = SimpleNamespace(m_probability=0.5, u_probability=0.5, _m_probability=5e-7, _u_probability=0.5)
    lv_u_sub = SimpleNamespace(m_probability=0.5, u_probability=0.5, _m_probability=0.5, _u_probability=5e-7)
    lv_eq = SimpleNamespace(m_probability=0.5, u_probability=0.5, _m_probability=1e-6, _u_probability=1e-6)
    lv_hi = SimpleNamespace(m_probability=0.5, u_probability=0.5, _m_probability=2e-6, _u_probability=2e-6)
    snap_lnk = SimpleNamespace(
        _settings_obj=SimpleNamespace(
            comparisons=[
                SimpleNamespace(output_column_name="c_m", _comparison_levels_excluding_null=[lv_m_sub]),
                SimpleNamespace(output_column_name="c_u", _comparison_levels_excluding_null=[lv_u_sub]),
                SimpleNamespace(output_column_name="c_eq", _comparison_levels_excluding_null=[lv_eq]),
                SimpleNamespace(output_column_name="c_hi", _comparison_levels_excluding_null=[lv_hi]),
            ]
        )
    )
    _, subfloor = _c.trained_prob_snapshots(snap_lnk)
    assert subfloor == {"c_m", "c_u"}

    overlap_owner = SimpleNamespace(
        _db_api=SimpleNamespace(
            _created_tables={"__splink__a"}, _registered_table_names={"__splink__a", "__splink__b", "plain_tbl"}
        )
    )
    assert _c.splink_table_names(overlap_owner) == {"__splink__a", "__splink__b"}

    con = duckdb.connect(":memory:")
    try:
        con.execute('CREATE TABLE "__splink__df_main_abc1234" (x INT)')
        con.execute('CREATE TABLE "__splink__bridges_abc1234" (x INT)')
        con.execute('CREATE TABLE "__splink__q""x_abc1234" (x INT)')
        con.execute('CREATE TABLE "__splink__keep_zzz9999" (x INT)')
        created = {"__splink__df_main_abc1234", "__splink__keep_zzz9999"}
        reg = {"__splink__df_main_abc1234", "__splink__keep_zzz9999"}
        owner = SimpleNamespace(_db_api=SimpleNamespace(_created_tables=created, _registered_table_names=reg))
        _c.drop_created_tables(con, owner, keep={"__splink__keep_zzz9999", "not_created_keep"})

        rem = {
            r[0]
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '__splink__%'"
            ).fetchall()
        }
        assert rem == {"__splink__keep_zzz9999"}
        assert created == {"__splink__keep_zzz9999"}
        assert reg == {"__splink__keep_zzz9999"}
    finally:
        con.close()
