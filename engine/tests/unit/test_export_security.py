"""Unit tests for export security, weighted Excel row-limit checks, Windows drive roots, and atomic staging."""

from __future__ import annotations

import csv
import os
import threading
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pyarrow.parquet as pq
import pytest

import fused_engine.export as export_mod
from fused_engine import sqlutil as su
from fused_engine.api.routers import outputs as outputs_router
from fused_engine.jobs.manager import JobContext
from fused_engine.sqlutil import table_exists
from fused_engine.storage.models import Job, ModelVersion, Synonym
from fused_engine.storage.store import ProjectStore


def test_execute_clusters_export_job_weighted_where_before_excel_limit_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify T6-02 & PA1-A2-01: weighted view exists before Excel WHERE row-limit check and cleans up on error."""
    assert outputs_router.execute_clusters_export_job is export_mod.execute_clusters_export_job

    with ProjectStore(tmp_path / "proj_cl_exp") as st:
        st.initialize_layout("ClustersExport")
        st.write_config({**st.read_config(), "link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}]})
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    ModelVersion(
                        version="v0001",
                        kind="em",
                        blocking_hash="bh1",
                        applied=True,
                        threshold_weight=0.0,
                        settings_json={},
                    ),
                    Job(id="j_exp_ok", kind="export", status="running"),
                    Job(id="j_exp_lim", kind="export", status="running"),
                ]
            )
            s.commit()

        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR, source_dataset VARCHAR); "
            "INSERT INTO clusters_v0001 VALUES ('c1', '1', 'a'), ('c1', '2', 'b'), ('c2', '3', 'a'); "
            "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO scored_pairs VALUES ('a', '1', 'b', '2', 4.5);"
        )

        out_xlsx = st.project_dir / "exports" / "weighted.xlsx"
        params_ok: dict[str, Any] = {
            "format": "xlsx",
            "destination_path": str(out_xlsx),
            "model_version": "v0001",
            "where_clause": "min_weight >= 4.0 AND max_weight <= 5.0 AND mean_weight >= 4.0",
        }
        res_path = export_mod.execute_clusters_export_job(
            JobContext("j_exp_ok", "export", params_ok, st, threading.Event())
        )
        assert res_path == out_xlsx.resolve()
        assert out_xlsx.is_file()

        monkeypatch.setattr(export_mod, "EXCEL_MAX_DATA_ROWS", 1)
        out_lim = st.project_dir / "exports" / "over_limit.xlsx"
        params_lim: dict[str, Any] = {
            "format": "xlsx",
            "destination_path": str(out_lim),
            "model_version": "v0001",
            "where_clause": "min_weight >= 4.0",
        }
        with pytest.raises(ValueError, match="EXCEL_ROW_LIMIT_EXCEEDED"):
            export_mod.execute_clusters_export_job(JobContext("j_exp_lim", "export", params_lim, st, threading.Event()))
        leaked = con.execute("SELECT view_name FROM duckdb_views() WHERE view_name LIKE '_fuse_cl_exp_%'").fetchall()
        assert leaked == []


def test_resolve_local_export_abs_accepts_lowercase_windows_drive_letter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify T6-03: lowercase Windows drive letters (e.g. c:\\exports\\out.csv) pass _resolve_local_export_abs."""
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(os.path, "realpath", lambda p: str(p))
    monkeypatch.setattr(os.path, "normpath", lambda p: str(p))

    assert str(export_mod._resolve_local_export_abs(Path("c:\\Users\\user\\out.csv"))) == "c:\\Users\\user\\out.csv"
    assert str(export_mod._resolve_local_export_abs(Path("D:\\exports\\out.parquet"))) == "D:\\exports\\out.parquet"
    with pytest.raises(ValueError, match="local drive"):
        export_mod._resolve_local_export_abs(Path("\\\\server\\share\\out.csv"))
    with pytest.raises(ValueError, match="local drive"):
        export_mod._resolve_local_export_abs(Path("1:\\bad\\out.csv"))

    monkeypatch.setattr(os, "name", "posix")
    monkeypatch.setattr(os, "sep", "/")
    assert (
        str(su.resolve_local_abs_path("/exports/fuse_out.csv", subject="Export destination")) == "/exports/fuse_out.csv"
    )
    with pytest.raises(ValueError, match="local filesystem root"):
        su.resolve_local_abs_path("relative/out.csv", subject="Export destination")


def test_export_to_parquet_validates_compression_and_row_group_size(tmp_path: Path) -> None:
    """Verify PA2-A6-02: export_to_parquet enforces compression allowlist and integer row_group_size."""
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE t_exp (id INT, name VARCHAR); INSERT INTO t_exp VALUES (1, 'Ada'), (2, 'Grace')")
        out_pq = tmp_path / "valid.parquet"
        res = export_mod.export_to_parquet(
            out_pq, store=None, con=con, table_name="t_exp", compression="snappy", row_group_size=0
        )
        assert res == out_pq.resolve()
        meta = pq.read_metadata(res)
        assert meta.num_rows == 2
        assert meta.row_group(0).column(0).compression == "SNAPPY"

        with pytest.raises(ValueError, match="Unsupported Parquet compression"):
            export_mod.export_to_parquet(
                tmp_path / "bad_c.parquet",
                store=None,
                con=con,
                table_name="t_exp",
                compression="ZSTD); DROP TABLE t_exp; --",
            )
        with pytest.raises(ValueError, match="Invalid Parquet row_group_size"):
            export_mod.export_to_parquet(
                tmp_path / "bad_bool.parquet", store=None, con=con, table_name="t_exp", row_group_size=True
            )
        with pytest.raises(ValueError, match="invalid literal"):
            export_mod.export_to_parquet(
                tmp_path / "bad_str.parquet", store=None, con=con, table_name="t_exp", row_group_size="not_an_int"
            )
        assert table_exists(con, "t_exp")
    finally:
        con.close()


def test_atomic_export_and_lineage_use_randomized_staging_names_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify PA2-A6-03 & PA3-A6-03: staging files include random 8-hex tokens, clean up on failure, and sort lineage libraries consistently."""
    seen_srcs: list[str] = []
    orig_replace = su.replace_atomic

    def _spy_replace(src: Path, dst: Path) -> None:
        seen_srcs.append(src.name)
        orig_replace(src, dst)

    monkeypatch.setattr(su, "replace_atomic", _spy_replace)
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE t_csv (id INT); INSERT INTO t_csv VALUES (1)")
        with ProjectStore(tmp_path / "proj_lin") as st:
            st.initialize_layout("LinProj")
            cfg = {**st.read_config(), "libraries": [{"category": "org", "term": "extra_cfg"}]}
            st.write_config(cfg)
            with st.get_sqlite_session() as s:
                s.add_all(
                    [
                        Synonym(
                            id="syn_1",
                            category="org",
                            term="Zeta",
                            canonical="Z",
                            variants_json=[],
                            scope="project",
                            created_at=datetime.now(UTC),
                        ),
                        Synonym(
                            id="syn_2",
                            category="org",
                            term="alpha",
                            canonical="A",
                            variants_json=[],
                            scope="project",
                            created_at=datetime.now(UTC),
                        ),
                    ]
                )
                s.commit()

            dest = st.project_dir / "exports" / "out.csv"
            export_mod.export_to_csv(dest, store=st, con=con, table_name="t_csv")
            pkg = outputs_router.get_model_package(model_version=None, destination_path=None, store=st)
            assert pkg.libraries_snapshot == export_mod.collect_lineage_libraries(st, cfg)
            assert [r["term"] for r in pkg.libraries_snapshot] == ["alpha", "Zeta", "extra_cfg"]

        assert len(seen_srcs) == 2
        part_name = next(n for n in seen_srcs if n.endswith(".part"))
        tmp_name = next(n for n in seen_srcs if n.endswith(".tmp"))
        assert len(part_name.split(".")[-2]) == 8
        assert len(tmp_name.split(".")[-2]) == 8

        def _boom_replace(_src: Path, _dst: Path) -> None:
            raise OSError("replace_boom")

        monkeypatch.setattr(su, "replace_atomic", _boom_replace)
        fail_dest = tmp_path / "fail_out.csv"
        with pytest.raises(OSError, match="replace_boom"):
            export_mod._write_atomic_export(
                con, "SELECT * FROM t_csv", fail_dest, "csv", "FORMAT CSV, HEADER true", None
            )
        assert list(tmp_path.glob("*.part")) == []
    finally:
        con.close()


def test_h01_m01_unified_export_destination_and_formula_sanitization(tmp_path: Path) -> None:
    """Verify H-01 unified export path policy (in-project confined to exports/, external allowed, traversal/UNC/suffix rejected) and M-01 CHR(10)/LTRIM/non-scalar sanitization."""
    with ProjectStore(tmp_path / "proj_h01") as st:
        st.initialize_layout("H01Proj")
        exp_dir = (st.project_dir / "exports").resolve()
        assert (
            export_mod.resolve_export_destination("exports/nested/a.csv", st, allowed_suffixes=(".csv",))
            == exp_dir / "nested" / "a.csv"
        )
        ext_target = tmp_path / "user_downloads" / "report.csv"
        assert export_mod.resolve_export_destination(ext_target, st, allowed_suffixes=(".csv",)) == ext_target.resolve()

        for bad_target in (
            "../../escape.csv",
            "\\\\evil\\share\\out.csv",
            "//evil/share/out.csv",
            "C:rel.csv",
            "wrong.txt",
            st.project_dir / "project.sqlite.csv",
            st.project_dir / "cache" / "clusters.csv",
            st.project_dir / "exports",
            "bad*dir/out.csv",
            "CON/out.csv",
        ):
            with pytest.raises(ValueError, match=r".+"):
                export_mod.resolve_export_destination(bad_target, st, allowed_suffixes=(".csv",))

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TYPE mood_enum AS ENUM ('=evil_enum', 'happy');")
        con.execute(
            "CREATE TABLE m01_tbl (id INT, score DOUBLE, flag BOOLEAN, lf VARCHAR, ws VARCHAR, en mood_enum, tags VARCHAR[], meta STRUCT(k VARCHAR)); "
            "INSERT INTO m01_tbl VALUES "
            "(1, 2.5, true, CHR(10) || '=CMD()', ' \t\r\n+SUM(1,2)', '=evil_enum', ['=a'], {'k': 'v'}), "
            "(2, 3.0, false, 'plain', '  safe', 'happy', ['ok'], {'k': 'x'});"
        )
        csv_out = export_mod.export_to_csv(tmp_path / "m01.csv", con=con, table_name="m01_tbl", sanitize_formulas=True)
        with csv_out.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert rows[0]["lf"].startswith("'\n=CMD()")
        assert rows[0]["ws"].startswith("' \t\r\n+SUM(1,2)")
        assert rows[0]["en"] == "'=evil_enum"
        assert rows[1]["lf"] == "plain"
        assert rows[1]["ws"] == "  safe"
        assert rows[1]["en"] == "happy"

        xlsx_out = export_mod.export_to_excel(
            tmp_path / "m01.xlsx", con=con, table_name="m01_tbl", sanitize_formulas=True
        )
        with zipfile.ZipFile(xlsx_out, "r") as zf:
            sheet_xml = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
            assert "=evil_enum" in sheet_xml
            assert "&apos;=evil_enum" in sheet_xml or "'=evil_enum" in sheet_xml

        pq_out = export_mod.export_to_parquet(
            tmp_path / "m01.parquet", con=con, table_name="m01_tbl", sanitize_formulas=True
        )
        pq_schema = {f.name: str(f.type) for f in pq.read_schema(pq_out)}
        assert "list" in pq_schema["tags"]
        assert "struct" in pq_schema["meta"]
    finally:
        con.close()


def test_excel_cluster_export_checks_base_table_before_weighted_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F-101: Excel cluster export checks row limit on base clusters table before creating weighted view unless WHERE uses weight columns."""
    with ProjectStore(tmp_path / "proj_f101") as st:
        st.initialize_layout("F101")
        st.write_config({**st.read_config(), "link_mode": "dedupe_only", "sources": [{"name": "a"}]})
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    ModelVersion(
                        version="v0001",
                        kind="em",
                        blocking_hash="bh1",
                        applied=True,
                        threshold_weight=0.0,
                        settings_json={},
                    ),
                    Job(id="j_f101_ok", kind="export", status="running"),
                    Job(id="j_f101_where", kind="export", status="running"),
                    Job(id="j_f101_over", kind="export", status="running"),
                ]
            )
            s.commit()
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE clusters_v0001 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0001 VALUES ('c1', '1'), ('c1', '2'), ('c2', '3'); CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1', '2', 4.5);"
        )

        seen_sql: list[str] = []
        orig_get_cur = st.get_duckdb_cursor

        class _SpyCursor:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
                seen_sql.append(sql)
                return self._inner.execute(sql, *args, **kwargs)

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

        monkeypatch.setattr(st, "get_duckdb_cursor", lambda: _SpyCursor(orig_get_cur()))

        # 1. No WHERE -> COUNT(*) runs on base clusters_v0001 BEFORE creating weighted view
        out_ok = st.project_dir / "exports" / "f101_ok.xlsx"
        export_mod.execute_clusters_export_job(
            JobContext(
                "j_f101_ok",
                "export",
                {"format": "xlsx", "destination_path": str(out_ok), "model_version": "v0001"},
                st,
                threading.Event(),
            )
        )
        assert out_ok.is_file()
        cnt_idx = next(i for i, q in enumerate(seen_sql) if q.startswith("SELECT COUNT(*) FROM"))
        view_idx = next(
            i for i, q in enumerate(seen_sql) if "CREATE OR REPLACE VIEW" in q and "_fused_exp_clusters_" in q
        )
        assert cnt_idx < view_idx
        assert '"clusters_v0001"' in seen_sql[cnt_idx]
        assert "_fused_exp_clusters_" not in seen_sql[cnt_idx]

        # 2. Non-weight WHERE -> still checks base clusters_v0001 before weighted view
        seen_sql.clear()
        out_w = st.project_dir / "exports" / "f101_where.xlsx"
        export_mod.execute_clusters_export_job(
            JobContext(
                "j_f101_where",
                "export",
                {
                    "format": "xlsx",
                    "destination_path": str(out_w),
                    "model_version": "v0001",
                    "where_clause": "cluster_id = 'c1'",
                },
                st,
                threading.Event(),
            )
        )
        cnt_idx_w = next(i for i, q in enumerate(seen_sql) if q.startswith("SELECT COUNT(*) FROM"))
        view_idx_w = next(
            i for i, q in enumerate(seen_sql) if "CREATE OR REPLACE VIEW" in q and "_fused_exp_clusters_" in q
        )
        assert cnt_idx_w < view_idx_w
        assert '"clusters_v0001"' in seen_sql[cnt_idx_w]

        # 3. Over limit without weight WHERE -> fails fast without ever creating weighted view
        seen_sql.clear()
        monkeypatch.setattr(export_mod, "EXCEL_MAX_DATA_ROWS", 1)
        with pytest.raises(ValueError, match="EXCEL_ROW_LIMIT_EXCEEDED"):
            export_mod.execute_clusters_export_job(
                JobContext(
                    "j_f101_over",
                    "export",
                    {
                        "format": "xlsx",
                        "destination_path": str(st.project_dir / "exports" / "f101_over.xlsx"),
                        "model_version": "v0001",
                    },
                    st,
                    threading.Event(),
                )
            )
        assert not any("_fused_exp_clusters_" in q for q in seen_sql)


def test_f052_owasp_column_headers_and_vt_ff_nbsp_cell_prefixes(tmp_path: Path) -> None:
    """Verify F-052: CSV/XLSX sanitize dangerous column headers (even INT/raw_columns) and \\x0b/\\x0c/\\u00a0 cell prefixes while Parquet preserves schema names."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            'CREATE TABLE f052_tbl ("=INT_HDR" INT, " +CMD()" VARCHAR, "\x0b@SUM" VARCHAR, "\u00a0-NEG" VARCHAR, safe_col VARCHAR); '
            "INSERT INTO f052_tbl VALUES "
            "(1, '\x0b=CMD()', '\x0c+SUM(1,2)', '\u00a0=HYPERLINK(\"x\")', '\u00a0plain'), "
            "(2, '\x0bplain', '\x0cplain', '\ufeff-1+1', '\u200b@A1');"
        )
        csv_out = export_mod.export_to_csv(
            tmp_path / "f052.csv", con=con, table_name="f052_tbl", sanitize_formulas=True, raw_columns=[" +CMD()"]
        )
        with csv_out.open("r", encoding="utf-8", newline="") as f:
            reader = list(csv.reader(f))
        assert reader[0] == ["'=INT_HDR", "' +CMD()", "'\x0b@SUM", "'\u00a0-NEG", "safe_col"]
        # raw_columns opted out of cell sanitization for " +CMD()", while header was still sanitized
        assert reader[1][1] == "\x0b=CMD()"
        assert reader[1][2] == "'\x0c+SUM(1,2)"
        assert reader[1][3] == '\'\u00a0=HYPERLINK("x")'
        assert reader[1][4] == "\u00a0plain"
        assert reader[2][2] == "'\x0cplain"
        assert reader[2][3] == "'\ufeff-1+1"
        assert reader[2][4] == "'\u200b@A1"

        # Without raw_columns, \x0b=CMD() and \x0bplain cells are neutralized
        csv_all = export_mod.export_to_csv(
            tmp_path / "f052_all.csv", con=con, table_name="f052_tbl", sanitize_formulas=True
        )
        with csv_all.open("r", encoding="utf-8", newline="") as f:
            rows_all = list(csv.reader(f))
        assert rows_all[1][1] == "'\x0b=CMD()"
        assert rows_all[2][1] == "'\x0bplain"

        # XLSX also sanitizes headers and \x0b/\x0c/\u00a0 cells
        xlsx_out = export_mod.export_to_excel(
            tmp_path / "f052.xlsx", con=con, table_name="f052_tbl", sanitize_formulas=True
        )
        with zipfile.ZipFile(xlsx_out, "r") as zf:
            xml = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
            assert "&apos;=INT_HDR" in xml or "'=INT_HDR" in xml
            assert "&apos;\u00a0=HYPERLINK" in xml or "'\u00a0=HYPERLINK" in xml

        # Parquet keeps original column names intact
        pq_out = export_mod.export_to_parquet(
            tmp_path / "f052.parquet", con=con, table_name="f052_tbl", sanitize_formulas=True
        )
        assert [f.name for f in pq.read_schema(pq_out)] == ["=INT_HDR", " +CMD()", "\x0b@SUM", "\u00a0-NEG", "safe_col"]

        # Empty clusters fallback also sanitizes dangerous column headers for CSV (incl. interleaved whitespace + ZWSP/BOM)
        fb_sql = export_mod._build_export_select_sql(
            con, "clusters", "csv", ["=evil_hdr", " \u200b=CMD()", "\u00a0\ufeff=CMD()", "id"], None, True, None
        )
        assert '"\'=evil_hdr"' in fb_sql
        assert '"\' \u200b=CMD()"' in fb_sql
        assert '"\'\u00a0\ufeff=CMD()"' in fb_sql
    finally:
        con.close()


def test_f106_resolve_export_destination_blocks_mixed_slash_unc_and_device_before_realpath(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F-106: resolve_export_destination rejects mixed-slash UNC, extended UNC, and Win32 device prefixes before os.path.realpath."""
    with ProjectStore(tmp_path / "proj_f106") as st:
        st.initialize_layout("F106")
        orig_realpath = os.path.realpath
        called_with: list[str] = []

        def _spy_realpath(p: Any, *args: Any, **kwargs: Any) -> str:
            called_with.append(str(p))
            return str(orig_realpath(p, *args, **kwargs))

        monkeypatch.setattr(os.path, "realpath", _spy_realpath)
        for bad in (
            r"\\evil\share\out.csv",
            "//evil/share/out.csv",
            r"\/evil\share\out.csv",
            r"/\evil/share/out.csv",
            r"\\?\UNC\evil\share\out.csv",
            r"\/?\UNC\evil\share\out.csv",
            r"/\?\C:\out.csv",
            r"\\.\pipe\out.csv",
            "//./COM1.csv",
            r"\??\UNC\evil\share\out.csv",
            r"\??\C:\out.csv",
        ):
            called_with.clear()
            with pytest.raises(ValueError, match="UNC or Windows device"):
                export_mod.resolve_export_destination(bad, st, allowed_suffixes=(".csv",))
            assert called_with == [], f"os.path.realpath called before UNC guard for {bad!r}: {called_with}"
