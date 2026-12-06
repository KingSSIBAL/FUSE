"""Consolidated ingestion, profiling, normalization, and blocking/comparisons integration tests."""

from __future__ import annotations

import dataclasses
import html
import io
import math
import threading
import zipfile
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import pytest

from fused_engine import blocking, ingest, profile, schemas
from fused_engine.api.routers.projects import load_project_dataset
from fused_engine.jobs.manager import JobManager, job_manager
from fused_engine.splink_layer.settings import build_splink_comparison, create_block_on_rule
from fused_engine.sqlutil import escape_identifier
from fused_engine.storage.models import JobCheckpoint
from fused_engine.storage.store import ProjectStore, hydrate_views

from .conftest import wait_for_job, wait_for_job_async

if TYPE_CHECKING:
    from pathlib import Path

    import duckdb
    from httpx import AsyncClient


def _xlsx_bytes(rows: list[list[Any]], sheet: str = "Sheet1") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>',
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        )
        zf.writestr(
            "xl/workbook.xml",
            f'<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="{sheet}" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>',
        )
        r_xml = [
            f'<row r="{ri}">{"".join(f"<c r=\x22{chr(65 + ci)}{ri}\x22><v>{v}</v></c>" if isinstance(v, (int, float)) else f"<c r=\x22{chr(65 + ci)}{ri}\x22 t=\x22inlineStr\x22><is><t>{html.escape(str(v), quote=False)}</t></is></c>" for ci, v in enumerate(r) if v is not None)}</row>'
            for ri, r in enumerate(rows, 1)
        ]
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            f'<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>{"".join(r_xml)}</sheetData></worksheet>',
        )
    return buf.getvalue()


@pytest.mark.parametrize(
    ("tag", "payload", "expected"),
    [
        ("utf8", b"id,name\n1,Alice\n2,Bob\n", "Alice"),
        ("utf8_bom", b"\xef\xbb\xbfid,name\n1,Charlie\n2,Diana\n", "Charlie"),
        ("utf16", "id,name\n1,Élodie\n2,Zoë\n".encode("utf-16"), "Élodie"),
        ("cp1252", "id,name\n1,Café\n2,Naïve\n".encode("cp1252"), "Café"),
    ],
)
def test_csv_bom_and_charset_ingest(
    temp_project_store: ProjectStore, tmp_path: Path, tag: str, payload: bytes, expected: str
) -> None:
    (f := tmp_path / f"{tag}.csv").write_bytes(payload)
    res = ingest.IngestPipeline(temp_project_store).ingest_source(f"s_{tag}", f)
    con = temp_project_store.get_duckdb_connection()
    assert res.row_count == 2
    assert "id" in res.columns
    assert "\ufeffid" not in res.columns
    assert con.execute(f'SELECT name FROM "src_s_{tag}" ORDER BY id').fetchone() == (expected,)
    assert (
        "ZSTD"
        in str(
            (
                con.execute(
                    f"SELECT compression FROM parquet_metadata('{res.parquet_path.as_posix()}') LIMIT 1"
                ).fetchone()
                or ("",)
            )[0]
        ).upper()
    )


def test_readers_format_detection(tmp_path: Path) -> None:
    assert (
        ingest.sanitize_column_name('\ufeff"id"'),
        ingest.sanitize_column_name('" \ufeff id "'),
        ingest.sanitize_column_name("  ", index=3),
    ) == ("id", "id", "column_3")
    (tmp_path / "empty.csv").write_bytes(b"")
    with pytest.raises(ingest.EmptyFileError, match="empty"):
        ingest.detect_file_format(tmp_path / "empty.csv")
    (src := tmp_path / "t.csv").write_text("a,b\n1,2", encoding="utf-8")
    (tmp_path / "t.tsv").write_text("a\tb\n1\t2", encoding="utf-8")
    assert (ingest.detect_file_format(src), ingest.detect_file_format(tmp_path / "t.tsv")) == (
        ingest.SourceFormat.CSV,
        ingest.SourceFormat.TSV,
    )
    for fn, raw in (("old.xls", b"legacy"), ("disguised.csv", ingest.OLE2_MAGIC + b"stream")):
        (tmp_path / fn).write_bytes(raw)
        with pytest.raises(ingest.LegacyExcelFormatError, match=r"(?i)xls|excel|ole2"):
            ingest.detect_file_format(tmp_path / fn)


def test_xlsx_parquet_presets_and_hostile_ingest(temp_project_store: ProjectStore, tmp_path: Path) -> None:
    pipe = ingest.IngestPipeline(temp_project_store)
    con = temp_project_store.get_duckdb_connection()
    for tag, txt in (
        ("ragged", 'id,n,c\n1,"A\nB",L\n2,He "hi"\n'),
        ("extra", "id,n\n1,A,E1,E2\n2,B\n"),
        ("dup", "__row,t\n99,F\n88,S\n"),
    ):
        (p := tmp_path / f"{tag}.csv").write_text(txt, encoding="utf-8")
        assert pipe.ingest_source(tag, p).row_count == 2
    assert con.execute("SELECT __row, t FROM src_dup ORDER BY __row").fetchall() == [(1, "F"), (2, "S")]
    (no_id := tmp_path / "noid.csv").write_text("fn,ln\nA,S\n", encoding="utf-8")
    assert pipe.ingest_source("no_id", no_id, unique_id_col="id").unique_id_col == "__row"
    with pytest.raises(ValueError, match="custom_pk"):
        pipe.ingest_source("bad_pk", no_id, unique_id_col="custom_pk")
    con.execute('DROP VIEW "src_dup"')
    assert "src_dup" in hydrate_views(temp_project_store)

    (xf := tmp_path / "co.xlsx").write_bytes(
        _xlsx_bytes([["emp_id", "dept"], [101, "Eng"], [102, "Sales"]], "Employees")
    )
    assert ingest.get_xlsx_sheets(xf) == ["Employees"]
    assert pipe.ingest_source("company", xf).row_count == 2
    with pytest.raises(ingest.SheetNotFoundError, match="Missing"):
        ingest.inspect_source(con, xf, sheet="Missing")

    hidden_xf = tmp_path / "hidden_sheets.xlsx"
    with (
        zipfile.ZipFile(io.BytesIO(_xlsx_bytes([["emp_id", "dept"], [1, "Ops"]], "Visible")), "r") as zin,
        zipfile.ZipFile(hidden_xf, "w", zipfile.ZIP_DEFLATED) as zout,
    ):
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "xl/workbook.xml":
                data = (
                    b'<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                    b'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
                    b'<sheet name="InternalLookup" sheetId="1" state="hidden" r:id="rId1"/>'
                    b'<sheet name="SecretMeta" sheetId="2" state="veryHidden" r:id="rId1"/>'
                    b'<sheet name="Visible" sheetId="3" r:id="rId1"/>'
                    b"</sheets></workbook>"
                )
            zout.writestr(item, data)
    assert ingest.get_xlsx_sheets(hidden_xf) == ["Visible"]
    assert pipe.ingest_source("vis_co", hidden_xf).row_count == 1
    with patch.object(zipfile.ZipFile, "getinfo", return_value=zipfile.ZipInfo("xl/workbook.xml")) as m_gi:
        m_gi.return_value.file_size = 16 * 1024 * 1024 + 1
        with pytest.raises(ingest.CorruptedFileError, match="16 MiB"):
            ingest.get_xlsx_sheets(hidden_xf)
    vpq = tmp_path / "v.parquet"
    zpq = tmp_path / "z.parquet"
    con.execute(
        f"COPY (SELECT 1 AS \"__row\", 'A' AS \"Name (L)\", ['t1'] AS tags) TO '{vpq.as_posix()}' (FORMAT PARQUET); COPY (SELECT 1 AS id WHERE 1=0) TO '{zpq.as_posix()}' (FORMAT PARQUET)"
    )
    assert (pipe.ingest_source("var", vpq).row_count, pipe.ingest_source("z", zpq).row_count) == (1, 0)
    for fn, raw, exc in (
        ("bad.xlsx", b"PK\x03\x04garbage", ingest.CorruptedFileError),
        ("ole.xlsx", ingest.OLE2_MAGIC + b"\x00" * 512, ingest.LegacyExcelFormatError),
        ("tr.parquet", b"PAR1" + b"\x00" * 32, ingest.CorruptedFileError),
    ):
        (tmp_path / fn).write_bytes(raw)
        with pytest.raises(exc):
            pipe.ingest_source(fn.split(".")[0], tmp_path / fn)
    with ProjectStore.open_project(tmp_path / "preset_proj") as pstore:
        try:
            ds = load_project_dataset("fake_1000", store=pstore)
            assert ds.preset_applied is True
            assert ds.row_count == 1000
        finally:
            job_manager.cancel_store_jobs(pstore)


@pytest.mark.asyncio
async def test_ingest_preview_and_sources_api(
    temp_project_store: ProjectStore, client: AsyncClient, tmp_path: Path
) -> None:
    assert ingest.get_source_preview(temp_project_store, "missing").total_rows == 0
    with ProjectStore(":memory:") as ms:
        ms.initialize_layout("M")
        mp = ingest.get_effective_sources_dir(ms) / "ms.parquet"
        ms.get_duckdb_connection().execute(f"COPY (SELECT 1 AS id, 'hi' AS val) TO '{mp.as_posix()}' (FORMAT PARQUET)")
        assert ingest.get_source_preview(ms, "ms").rows[0]["val"] == "hi"

    (tmp_path / "l.xls").write_bytes(b"old")
    (tmp_path / "a.zip").write_bytes(b"PK\x03\x04x")
    (csv_f := tmp_path / "api.csv").write_text("k,v\n1,test\n", encoding="utf-8")
    for nm, fp, code in (
        ("s", "Z:\\missing.csv", 400),
        ("s", str(tmp_path / "l.xls"), 422),
        ("s", str(tmp_path / "a.zip"), 400),
        ("name; DROP TABLE u;--", str(csv_f), 400),
        ("../../../etc/passwd", str(csv_f), 400),
        ("bad-dash", str(csv_f), 400),
    ):
        assert (await client.post("/api/v1/sources", json={"name": nm, "file_path": fp})).status_code == code
    try:
        r_ok = await client.post("/api/v1/sources", json={"name": "api_src", "file_path": str(csv_f)})
        assert r_ok.status_code == 202
        await wait_for_job_async(temp_project_store, r_ok.json()["job_id"])
        assert (await client.get("/api/v1/sources/api_src/preview")).json()["rows"][0]["v"] == "test"
    finally:
        job_manager.cancel_store_jobs(temp_project_store)
    (wide := tmp_path / "wide.csv").write_text(
        "\n".join(["id,wide_text", *[f"{i},{'x' * 2500}" for i in range(12)]]), encoding="utf-8"
    )
    rw = (await client.post("/api/v1/sources/preview", json={"file_path": str(wide), "limit": 5})).json()
    assert (len(rw["rows"]), len(rw["rows"][0]["wide_text"]), rw["total_rows"]) == (5, 1000, 12)


def test_ingest_job_checkpoints_cancel_and_cursor_cleanup(
    temp_project_store: ProjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (csv_f := tmp_path / "job_api.csv").write_text("k,v\n1,test\n", encoding="utf-8")
    jm = JobManager()
    try:
        j1 = jm.submit_job(
            temp_project_store, "import", {"name": "j_src", "file_path": str(csv_f)}, ingest.run_ingest_job
        )
        assert wait_for_job(temp_project_store, j1).status == "done"
        with temp_project_store.get_sqlite_session() as s:
            assert {cp.step for cp in s.query(JobCheckpoint).filter_by(job_id=j1).all()} >= {
                "convert",
                "synthesize_view",
                "register",
            }

        ev = threading.Event()
        orig = ingest.IngestPipeline._convert_to_parquet

        def _hook(sp: Path, op: Path, job_ctx: Any = None, **kw: Any) -> None:
            if job_ctx and job_ctx.params.get("name") == "c_src":
                (ingest.get_effective_sources_dir(temp_project_store) / "c_src.parquet").write_bytes(b"part")
                ev.set()
                job_ctx.cancel_flag.wait(timeout=5.0)
                job_ctx.check_cancelled()
            orig(ingest.IngestPipeline(temp_project_store), sp, op, job_ctx=job_ctx, **kw)

        with patch.object(ingest.IngestPipeline, "_convert_to_parquet", side_effect=_hook):
            jc = jm.submit_job(
                temp_project_store, "import", {"name": "c_src", "file_path": str(csv_f)}, ingest.run_ingest_job
            )
            assert ev.wait(timeout=5.0)
            assert jm.cancel_job(jc)
            assert wait_for_job(temp_project_store, jc).status == "cancelled"
            assert not (ingest.get_effective_sources_dir(temp_project_store) / "c_src.parquet").exists()
        (bpq := tmp_path / "bad_j.parquet").write_bytes(b"PAR1broken")
        assert (
            wait_for_job(
                temp_project_store,
                jm.submit_job(
                    temp_project_store, "import", {"name": "f_src", "file_path": str(bpq)}, ingest.run_ingest_job
                ),
            ).status
            == "failed"
        )
    finally:
        jm.shutdown()
        job_manager.cancel_store_jobs(temp_project_store)

    c1 = MagicMock()
    c2 = MagicMock()
    c1.execute.side_effect = RuntimeError("unmounted")
    c2.query.side_effect = RuntimeError("q_err")
    c2.execute.return_value.fetchall.return_value = [("id", "BIGINT", "YES")]
    monkeypatch.setattr(temp_project_store, "get_duckdb_cursor", MagicMock(return_value=c1))
    assert ingest.get_source_preview(temp_project_store, "m_src", limit=99999, offset=-50).total_rows == 0
    assert c1.close.called
    monkeypatch.setattr(temp_project_store, "get_duckdb_cursor", MagicMock(return_value=c2))
    with (
        patch("fused_engine.ingest._resolve_preview_ref", return_value='"src_m_src"'),
        pytest.raises(RuntimeError, match="q_err"),
    ):
        ingest.get_source_preview(temp_project_store, "m_src", limit=99999, offset=-50)
    c2.query.assert_called_once_with('SELECT "id" FROM "src_m_src" LIMIT 1000 OFFSET 0')


def test_analytical_profiling_metrics_histograms_junk_and_suggester(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
) -> None:
    con = ephemeral_duckdb_con
    con.execute(
        "CREATE TABLE test_types (c_tiny TINYINT, c_int INTEGER, c_big BIGINT, c_huge HUGEINT, c_utiny UTINYINT, c_ubig UBIGINT, c_double DOUBLE, c_dec DECIMAL(38,10), c_varchar VARCHAR, c_date DATE, c_ts TIMESTAMP, c_bool BOOLEAN, c_uuid UUID, c_list INT[], c_struct STRUCT(id INT, label VARCHAR), c_map MAP(VARCHAR, INT)); "
        "INSERT INTO test_types VALUES "
        "(-120,-1000,-9000000000000000000,-99999999999999999999999999999999999::HUGEINT,0,0,-999.9,-123456789.9876543210,'10',DATE '1900-01-01',TIMESTAMP '1970-01-01 00:00:00',false,'a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11'::UUID,[10,20],{'id':1,'label':'a'},map(['k1'],[1])),"
        "(127,100,9223372036854775807,99999999999999999999999999999999999::HUGEINT,255,18446744073709551615::UBIGINT,100.1,123456789.9876543210,'2',DATE '2099-12-31',TIMESTAMP '2099-12-31 23:59:59',true,'b0eebc99-9c0b-4ef8-bb6d-6bb9bd380a22'::UUID,[30,40],{'id':2,'label':'b'},map(['k2'],[2])),"
        "(NULL,2,NULL,NULL,NULL,NULL,0.0,NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL)"
    )
    m = {
        str(r[0]): profile.profile_column_metrics_and_junk(con, "test_types", str(r[0]), str(r[1]))[0]
        for r in con.execute("DESCRIBE test_types").fetchall()
    }
    assert (
        m["c_int"].min_value,
        m["c_int"].max_value,
        m["c_varchar"].min_value,
        m["c_date"].max_value,
        m["c_list"].distinct_count,
    ) == ("-1000", "100", "10", "2099-12-31", 2)
    special_cols = ("select", 'col"q', "col space", "col_🚀")
    col_defs = ", ".join(f"{escape_identifier(c)} VARCHAR" for c in special_cols)
    con.execute(
        f"CREATE TABLE t_empty ({col_defs}); CREATE TABLE t_nulls (a VARCHAR); INSERT INTO t_nulls VALUES (NULL),(NULL); "
        "CREATE TABLE fq (s VARCHAR); INSERT INTO fq VALUES ('a'),('a'),('b'),(NULL); "
        "CREATE TABLE t_skew (v DOUBLE); INSERT INTO t_skew SELECT 1.0 FROM range(99); INSERT INTO t_skew VALUES (10000.0),('nan'::DOUBLE),('inf'::DOUBLE); "
        "CREATE TABLE t_single (v INT, d DATE); INSERT INTO t_single VALUES (42, DATE '2026-01-01'),(42, DATE '2026-01-01'); "
        "CREATE TABLE t_nan (v DOUBLE); INSERT INTO t_nan VALUES ('nan'::DOUBLE); CREATE TABLE t_junk (v VARCHAR)"
    )
    assert all(profile.profile_column_metrics_and_junk(con, "t_empty", c)[0].total_count == 0 for c in special_cols)
    assert profile.profile_column_metrics_and_junk(con, "t_nulls", "a", "VARCHAR")[0].null_percentage == 100.0
    assert profile.is_float_type("DOUBLE")
    assert profile.is_numeric_type("DECIMAL(10,2)")
    assert profile.is_temporal_type("TIMESTAMP")
    assert profile.compute_top_frequencies(con, "fq", "s", limit=5)[0].count == 2
    bk = profile.compute_histogram_buckets(con, "t_skew", "v", "DOUBLE", num_bins=10)
    assert len(bk) == 10
    assert (bk[0].count, bk[9].count) == (99, 1)
    assert math.isclose(float(bk[0].bucket_max or 0), float(bk[1].bucket_min or 0), rel_tol=1e-5)
    assert (
        len(profile.compute_histogram_buckets(con, "t_single", "v", "INT", num_bins=5)),
        len(profile.compute_histogram_buckets(con, "t_single", "d", "DATE", num_bins=5)),
        profile.compute_histogram_buckets(con, "t_nan", "v", "DOUBLE", num_bins=5),
    ) == (1, 1, [])

    con.executemany(
        "INSERT INTO t_junk VALUES (?)",
        [(v,) for v in ("  lead", "trail  ", "\x00ctrl", "\ufffdrep", "", "N/A", "null", "-", "l1\nl2\tc", None)],
    )
    _, js = profile.profile_column_metrics_and_junk(con, "t_junk", "v")
    assert (js.untrimmed_whitespace_count, js.control_char_count, js.empty_string_count, js.placeholder_count) == (
        2,
        2,
        1,
        4,
    )
    for col_n, dt, vals, exp_t in (
        ("email_address", "VARCHAR", ["a@b.com"], "email"),
        ("phone_num", "VARCHAR", ["+1-555-234-5678"], "phone"),
        ("full_name", "VARCHAR", ["Alice Walker"], "person_name"),
        ("created_at", "VARCHAR", ["2026-01-15"], "date"),
    ):
        assert profile.suggest_semantic_type(col_n, dt, sample_values=vals).suggested_type == exp_t
    assert (
        profile.suggest_semantic_type(
            "email", "INTEGER", sample_values=[101, 102], total_count=100, distinct_count=100
        ).suggested_type
        == "numeric_id"
    )
    assert (
        profile.suggest_semantic_type("file_name", "VARCHAR", sample_values=["report.pdf"]).suggested_type
        != "person_name"
    )


@pytest.mark.asyncio
async def test_profile_resumption_and_profile_api(
    client: AsyncClient, temp_project_store: ProjectStore, ephemeral_duckdb_con: duckdb.DuckDBPyConnection
) -> None:
    profile.ensure_profile_table(ephemeral_duckdb_con, "users")
    cp = profile.ColumnProfile(
        column_name="email",
        dtype="VARCHAR",
        total_count=10,
        null_count=0,
        null_percentage=0.0,
        distinct_count=10,
        min_value="a",
        max_value="z",
        avg_string_length=5.0,
        top_frequencies=[schemas.FrequencyItem(value="a", count=1, percentage=10.0)],
        histogram_buckets=[
            schemas.HistogramBucket(bucket_index=0, bucket_min=1.0, bucket_max=2.0, count=1, percentage=10.0)
        ],
        junk_stats=schemas.JunkStats(),
        suggested_semantic_type="email",
        confidence=0.9,
        profiled_at=datetime.now(UTC),
    )
    profile.save_column_profile(ephemeral_duckdb_con, "users", cp)
    assert profile.get_column_profile_cache(ephemeral_duckdb_con, "users", "email") is not None
    assert profile.invalidate_profile_cache(ephemeral_duckdb_con, "users")
    assert profile.get_profile_cache(ephemeral_duckdb_con, "users") is None

    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE OR REPLACE VIEW src_resumption AS SELECT row_number() OVER () AS __row, range::INT AS col_a, concat('v_', range) AS col_b FROM range(20); CREATE OR REPLACE VIEW src_products AS SELECT 'P1' AS sku"
    )
    seen: list[str] = []
    fail = [True]
    orig = profile.save_column_profile

    def _msave(c: duckdb.DuckDBPyConnection, s: str, p: profile.ColumnProfile) -> None:
        seen.append(p.column_name)
        if p.column_name == "col_b" and fail[0]:
            raise RuntimeError("boom")
        orig(c, s, p)

    jm = JobManager()
    try:
        with patch("fused_engine.profile.save_column_profile", side_effect=_msave):
            j: Any = None
            for attempt in (0, 1):
                fail[0] = attempt == 0
                seen.clear()
                j = wait_for_job(
                    temp_project_store,
                    jm.submit_job(
                        temp_project_store,
                        "profile",
                        {"source_name": "resumption"},
                        profile.run_profile_job,
                        job_id="p_res",
                    ),
                )
            assert j.status == "done"
            assert "col_a" not in seen
            assert "col_b" in seen
    finally:
        jm.shutdown()

    profile.ensure_profile_table(con, "clients")
    profile.save_column_profile(con, "clients", dataclasses.replace(cp, column_name="client_name"))
    r = await client.post(
        "/api/v1/profile", json=schemas.ProfileTriggerRequest(source_name="products", columns=["sku"]).model_dump()
    )
    assert r.status_code == 202
    try:
        await wait_for_job_async(temp_project_store, r.json()["job_id"])
        assert (await client.get("/api/v1/profile", params={"source_name": "clients"})).status_code == 200
        assert (await client.get("/api/v1/profile/clients/client_name")).status_code == 404
        mreq = schemas.MacroPreviewRequest(
            macro=schemas.MacroDefinition(
                id="m1",
                name="TL",
                input_column="n",
                output_column="nc",
                steps=[schemas.MacroStep(type="strip"), schemas.MacroStep(type="lower")],
            ),
            sample_values=["  ALICE  "],
        )
        assert (await client.post("/api/v1/normalize/macros/preview", json=mreq.model_dump())).json()[
            "output_values"
        ] == ["alice"]
    finally:
        job_manager.cancel_store_jobs(temp_project_store)


@pytest.mark.asyncio
async def test_blocking_and_comparisons_palette_api(
    client: AsyncClient,
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
    synthetic_people_table: str,
    skewed_dataset_table: str,
) -> None:
    ephemeral_duckdb_con.execute("LOAD splink_udfs")
    assert ephemeral_duckdb_con.execute("SELECT double_metaphone('Smith')").fetchone() == (["SM0", "XMT"],)
    assert (
        "surname" in create_block_on_rule("surname", salting_partitions=2).get_blocking_rule("duckdb").blocking_rule_sql
    )
    assert create_block_on_rule("first_name", arrays_to_explode=["dmeta_fn"]) is not None
    with pytest.raises(ValueError, match="Invalid, multi-statement, or prohibited SQL"):
        blocking.validate_blocking_sql("SELECT * FROM u; DROP TABLE u;--")
    c_ded = blocking.count_comparisons(
        con=ephemeral_duckdb_con,
        input_tables={synthetic_people_table: synthetic_people_table},
        rules=["l.surname = r.surname", "l.dob = r.dob"],
    )
    ephemeral_duckdb_con.execute(
        "CREATE TABLE sa (unique_id INT, surname VARCHAR); INSERT INTO sa VALUES (1,'Smith'),(2,'Jones'); CREATE TABLE sb (unique_id INT, surname VARCHAR); INSERT INTO sb VALUES (101,'Smith'),(102,'Smith')"
    )
    assert c_ded[0].pair_count == 4
    assert (
        blocking.count_comparisons(
            con=ephemeral_duckdb_con,
            input_tables={"sa": "sa", "sb": "sb"},
            rules=["l.surname = r.surname"],
            link_type="link_only",
        )[0].pair_count
        == 2
    )
    assert (
        blocking.detect_block_skew(
            con=ephemeral_duckdb_con,
            input_tables={skewed_dataset_table: skewed_dataset_table},
            rule="l.surname = r.surname",
            limit=2,
        )[0].block_size
        == 50
    )
    for fn, kw in (
        ("ExactMatch", {}),
        ("LevenshteinAtThresholds", {"distance_thresholds": [1, 2]}),
        ("JaroWinklerAtThresholds", {"score_thresholds": [0.92]}),
        ("ArrayIntersectAtSizes", {"size_thresholds": [1]}),
        ("NameComparison", {"dmeta_col_name": "dm"}),
    ):
        assert build_splink_comparison(fn, "col", **kw) is not None
    assert (await client.get("/api/v1/blocking/rules")).status_code == 200
    assert len((await client.get("/api/v1/comparisons/palette")).json()["comparisons"]) >= 10


@pytest.mark.parametrize(
    ("col", "dtype", "samples", "junk", "use_reservoir", "exp_type", "exp_norms", "exp_rule"),
    [
        ("cluster", "VARCHAR", ["1", "2"], None, False, "ground_truth", [], "ground_truth_exclusion(G-16)"),
        ("__fuse_truth_cluster", "BIGINT", [10, 20], None, False, "ground_truth", [], "ground_truth_exclusion(G-16)"),
        ("contact_val", "VARCHAR", None, None, True, "email", ["trim", "lower"], "value_pattern_dominant(email)"),
        ("col_d", "DATE", ["2024-01-15"], None, False, "date", ["trim", "date_iso"], "value_pattern_dominant(date)"),
        (
            "col_b",
            "BOOLEAN",
            [True, False],
            None,
            False,
            "boolean",
            ["trim", "lower"],
            "value_pattern_dominant(boolean)",
        ),
        (
            "col_ft",
            "VARCHAR",
            ["This is a long descriptive free text comment that clearly exceeds fifty characters."],
            None,
            False,
            "free_text",
            ["trim", "collapse_spaces"],
            "value_pattern_dominant(free_text)",
        ),
        (
            "misc_col",
            "VARCHAR",
            ["abc"],
            schemas.JunkStats(junk_percentage=60.0, untrimmed_whitespace_count=2, control_char_count=1),
            False,
            "unknown",
            ["trim", "collapse_spaces"],
            None,
        ),
    ],
)
def test_suggest_semantic_type_truth_fallback_types_and_junk(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection,
    col: str,
    dtype: str,
    samples: list[Any] | None,
    junk: schemas.JunkStats | None,
    use_reservoir: bool,
    exp_type: str,
    exp_norms: list[str],
    exp_rule: str | None,
) -> None:
    """Verify truth-column exclusion, DuckDB reservoir(100 ROWS) fallback, DATE/BOOLEAN/free_text scoring, and junk norm injection."""
    cur: duckdb.DuckDBPyConnection | None = None
    src_name: str | None = None
    if use_reservoir:
        ephemeral_duckdb_con.execute(
            "CREATE OR REPLACE TABLE src_res_fb (contact_val VARCHAR); INSERT INTO src_res_fb VALUES ('a@b.com'), ('c@d.org'), (NULL)"
        )
        cur, src_name = ephemeral_duckdb_con, "res_fb"

    res = profile.suggest_semantic_type(
        col, dtype, sample_values=samples, junk_stats=junk, cur=cur, source_name=src_name
    )

    assert res.suggested_type == exp_type
    assert res.recommended_normalizations == exp_norms
    if exp_rule is not None:
        assert exp_rule in res.matched_rules
    if junk is not None:
        assert res.confidence == 0.0
