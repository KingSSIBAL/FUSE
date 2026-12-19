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
from fused_engine.storage.models import Job, Label, LabelSet, ModelVersion, Synonym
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


def test_core_quote_col_sql_and_type_alias_boundaries() -> None:
    """Verify core.py P alias, _quote_export_ident, _export_col_alias, and _col_sql boundary branches."""
    import fused_engine.export.core as core_mod

    assert core_mod.P.__value__ == (Path | str)

    for bad_ident in ("", "a\x00b"):
        with pytest.raises(ValueError, match="Invalid SQL identifier"):
            core_mod._quote_export_ident(bad_ident)
    assert core_mod._quote_export_ident("select") == '"select"'
    assert core_mod._quote_export_ident("a b") == '"a b"'

    pq_fmt = "".join(["par", "quet"])
    assert core_mod._export_col_alias("=a", True, pq_fmt) == '"=a"'
    assert core_mod._col_sql(col="safe", ctype="INT", san=True, fmt="csv", san_header=True) == '"safe"'
    assert core_mod._col_sql("=INT_HDR", "INT", True, "csv") == '"=INT_HDR" AS "\'=INT_HDR"'
    assert core_mod._col_sql("m", "STRUCT(k VARCHAR)", True, pq_fmt) == '"m"'

    csv_struct = core_mod._col_sql("m", "STRUCT(k VARCHAR)", True, "csv")
    xlsx_struct = core_mod._col_sql("m", "STRUCT(k VARCHAR)", True, "xlsx")
    pq_str = core_mod._col_sql("m", "VARCHAR", True, "parquet")
    assert "CASE WHEN" in csv_struct
    assert '("m"::VARCHAR)' in csv_struct
    assert "CASE WHEN" in xlsx_struct
    assert "CASE WHEN" in pq_str
    assert "THEN ''''||\"m\"" in core_mod._col_sql("m", "VARCHAR", True, "csv")
    assert "THEN ''''||\"m\"" in core_mod._col_sql("m", "", True, "csv")


def test_formula_sanitization_unicode_ws_parity_and_wide_csv(tmp_path: Path) -> None:
    """Verify anchored regexp_matches handles Unicode/control prefixes and stays linear on wide CSV exports."""
    import csv

    import duckdb
    import pyarrow as pa

    import fused_engine.export.core as core_mod

    samples = [
        ("=1+1", "'=1+1"),
        ("+cmd", "'+cmd"),
        ("-1", "'-1"),
        ("@foo", "'@foo"),
        ("\tcmd", "'\tcmd"),
        ("\ncmd", "'\ncmd"),
        ("\x0bcmd", "'\x0bcmd"),
        ("\x0ccmd", "'\x0ccmd"),
        ("\rcmd", "'\rcmd"),
        (" \t\n\r\x0b\x0c\u00a0\u200b\u3000\ufeff=1", "' \t\n\r\x0b\x0c\u00a0\u200b\u3000\ufeff=1"),
        ("\u00a0+1", "'\u00a0+1"),
        ("\u200b-1", "'\u200b-1"),
        ("\u3000@x", "'\u3000@x"),
        ("\ufeff=x", "'\ufeff=x"),
        ("a\n=1", "a\n=1"),
        ("   hello", "   hello"),
        ("\x85=1", "\x85=1"),
        ("", ""),
    ]
    with duckdb.connect(":memory:") as con:
        vals = [s[0] for s in samples] + [None]
        con.register("edge_san", pa.table({"id": list(range(len(vals))), "val": pa.array(vals, type=pa.string())}))
        edge_csv = tmp_path / "edge.csv"
        core_mod.export_to_csv(edge_csv, con=con, table_name="edge_san", sanitize_formulas=True)
        with edge_csv.open("r", encoding="utf-8", newline="") as f:
            got = [row[1] for row in csv.reader(f)][1:]
        assert got == [s[1] for s in samples] + [""]

        wide_cols = {f"c_{i}": [f"=SUM({r})" if r % 10 == 0 else f"v_{r}_{i}" for r in range(1000)] for i in range(120)}
        con.register("wide_san", pa.table(wide_cols))
        wide_csv = tmp_path / "wide.csv"
        core_mod.export_to_csv(wide_csv, con=con, table_name="wide_san", sanitize_formulas=True)
        with wide_csv.open("r", encoding="utf-8", newline="") as f:
            wide_rows = list(csv.reader(f))
        assert len(wide_rows) == 1001
        assert len(wide_rows[0]) == 120
        assert wide_rows[1][0] == "'=SUM(0)"
        assert wide_rows[2][0] == "v_1_0"


def test_core_resolve_destination_edge_cases_and_disk_confinement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify resolve_export_destination kwonly, non-disk store, traversal messages, and exports/ boundary rules."""
    import ntpath
    from types import SimpleNamespace

    import fused_engine.export.core as core_mod

    out_obj = core_mod.resolve_export_destination(destination_path=tmp_path / "x.csv", store=object())  # type: ignore[arg-type]
    assert out_obj == (tmp_path / "x.csv").resolve()

    with pytest.raises(ValueError, match="Invalid export filename"):
        core_mod.resolve_export_destination(".", None)
    with pytest.raises(ValueError, match="traversal or drive-relative"):
        core_mod.resolve_export_destination("C:rel/out.csv", None)

    with ProjectStore(tmp_path / "proj_edges") as st:
        st.initialize_layout("EdgeProj")
        exp_root = (st.project_dir / "exports").resolve()
        with pytest.raises(ValueError, match="exports/ directory"):
            core_mod.resolve_export_destination(st.project_dir / "exports", st)
        assert core_mod.resolve_export_destination("exports", st) == exp_root / "exports"
        non_int_exp = "".join(["exp", "orts"])
        assert core_mod.resolve_export_destination(f"{non_int_exp}/out.csv", st) == exp_root / "out.csv"
        assert core_mod.resolve_export_destination("data/out.csv", st) == exp_root / "data" / "out.csv"
        assert core_mod.resolve_export_destination("z/out.csv", st) == exp_root / "z" / "out.csv"
        with pytest.raises(ValueError, match="exports/ directory"):
            core_mod._resolve_disk_store_export(".", Path(), st)

        seen_abs: list[Path] = []

        def _fake_local_abs(d: Path) -> Path:
            seen_abs.append(d)
            return Path("/abs/o.csv")

        monkeypatch.setattr(core_mod, "_resolve_local_export_abs", _fake_local_abs)
        monkeypatch.setattr(ntpath, "isabs", lambda p: str(p).startswith("/"))

        rel_abs = Path("rel_fake/o.csv")
        monkeypatch.setattr(core_mod, "os", SimpleNamespace(name="".join(["n", "t"]), sep=os.sep, path=os.path))
        assert core_mod._resolve_disk_store_export("/abs/o.csv", rel_abs, st) == Path("/abs/o.csv")
        assert seen_abs == [rel_abs]
        monkeypatch.setattr(core_mod, "os", SimpleNamespace(name="posix", sep=os.sep, path=os.path))
        assert core_mod._resolve_disk_store_export("/abs/o.csv", rel_abs, st) == exp_root / "rel_fake" / "o.csv"


def test_core_lineage_unlink_and_excel_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify scope=='project' filter, missing_ok=True cleanup, and excel guards."""
    import fused_engine.export.core as core_mod

    with ProjectStore(tmp_path / "proj_core_opts") as st:
        st.initialize_layout("CoreOpts")
        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    Synonym(
                        id="syn_p",
                        category="org",
                        term="proj_t",
                        canonical="P",
                        variants_json=[],
                        scope="project",
                        created_at=datetime.now(UTC),
                    ),
                    Synonym(
                        id="syn_s",
                        category="org",
                        term="sys_t",
                        canonical="S",
                        variants_json=[],
                        scope="global",
                        created_at=datetime.now(UTC),
                    ),
                ]
            )
            s.commit()
        assert [r["term"] for r in core_mod.collect_lineage_libraries(st, {})] == ["proj_t"]

        with pytest.raises(TypeError):
            core_mod.write_guild_lineage_json(tmp_path / "bad.json", metadata={"bad": object()})

        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE t_exp (id INT, name VARCHAR); INSERT INTO t_exp VALUES (1, 'Ada'), (2, 'Grace')")
        with pytest.raises(duckdb.CatalogException):
            core_mod._write_atomic_export(
                cur=con,
                sql="SELECT * FROM missing_tbl_xyz",
                dest=tmp_path / "missing.csv",
                fmt="csv",
                opts="FORMAT CSV, HEADER true",
                store=None,
            )

        xl_calls: list[str] = []
        orig_xl = export_mod.ensure_excel_extension

        def _spy_xl(c: Any) -> Any:
            xl_calls.append("xl")
            return orig_xl(c)

        monkeypatch.setattr(export_mod, "ensure_excel_extension", _spy_xl)
        core_mod._write_atomic_export(
            con,
            "SELECT id FROM t_exp",
            tmp_path / "xl_nonint.xlsx",
            "".join(["xl", "sx"]),
            "FORMAT xlsx, HEADER true",
            None,
        )
        assert xl_calls == ["xl"]
        core_mod._write_atomic_export(
            con, "SELECT id FROM t_exp", tmp_path / "yaml_fake.csv", "yaml", "FORMAT CSV, HEADER true", None
        )
        assert xl_calls == ["xl"]

        monkeypatch.setattr(export_mod, "EXCEL_MAX_DATA_ROWS", 1)
        with pytest.raises(ValueError, match="EXCEL_ROW_LIMIT_EXCEEDED"):
            core_mod._build_export_select_sql(
                cur=con, tbl="t_exp", fmt="".join(["xl", "sx"]), cols=None, where=None, san=False, raw_columns=None
            )
        assert "FROM" in core_mod._build_export_select_sql(con, "t_exp", "yaml", None, None, False, None)


def test_core_export_delimiter_rgs_and_prevalidated_dest(tmp_path: Path) -> None:
    """Verify default comma delimiter omission, parquet RGS clamping to 1, and prevalidated_dest handling."""
    import fused_engine.export.core as core_mod

    seen_sql: list[str] = []

    class _SpyCon:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
            seen_sql.append(sql)
            return self._inner.execute(sql, *args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    with ProjectStore(tmp_path / "proj_core_rgs") as st:
        st.initialize_layout("CoreRgs")
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE t_exp (id INT, name VARCHAR); INSERT INTO t_exp VALUES (1, 'Ada'), (2, 'Grace')")
        spy = _SpyCon(con)
        core_mod.export_to_csv(tmp_path / "comma.csv", con=spy, table_name="t_exp", delimiter="".join([","]))
        assert not any("DELIMITER" in q for q in seen_sql)
        seen_sql.clear()
        core_mod.export_to_parquet(tmp_path / "rgs1.parquet", con=spy, table_name="t_exp", row_group_size=1)
        assert any("ROW_GROUP_SIZE 1)" in q for q in seen_sql)
        seen_sql.clear()
        core_mod.export_to_parquet(tmp_path / "rgs_neg.parquet", con=spy, table_name="t_exp", row_group_size=-5)
        assert any("ROW_GROUP_SIZE 1)" in q for q in seen_sql)

        cache_csv = st.project_dir / "cache" / "ok.csv"
        assert (
            core_mod._run_export(
                cache_csv, "csv", "FORMAT CSV, HEADER true", store=st, table_name="t_exp", prevalidated_dest=True
            )
            == cache_csv.resolve()
        )
        with pytest.raises(ValueError, match="exports/ directory"):
            core_mod._run_export(
                cache_csv, "csv", "FORMAT CSV, HEADER true", store=st, table_name="t_exp", prevalidated_dest=False
            )


def test_clusters_multisource_and_scored_pair_info_branches(tmp_path: Path) -> None:
    """Verify _scored_source_has_multiple_datasets, is_multisource_clusters, and scored_pair_info edge cases."""
    import fused_engine.export.clusters as cl_mod

    con = duckdb.connect(":memory:")
    try:
        assert cl_mod._scored_source_has_multiple_datasets(con, "missing_sp") is False
        con.execute("CREATE TABLE sp_1col (source_dataset_l VARCHAR, unique_id_l VARCHAR)")
        assert cl_mod._scored_source_has_multiple_datasets(con, "sp_1col") is False

        con.execute("CREATE TABLE sp_1ds (source_dataset_l VARCHAR, source_dataset_r VARCHAR, unique_id_l VARCHAR)")
        con.execute("INSERT INTO sp_1ds VALUES ('a', 'a', '1'), ('src_a', 'norm_a', '2')")
        assert cl_mod._scored_source_has_multiple_datasets(con, "sp_1ds") is False

        con.execute("CREATE TABLE sp_2row (source_dataset_l VARCHAR, source_dataset_r VARCHAR, unique_id_l VARCHAR)")
        con.execute("INSERT INTO sp_2row VALUES ('a', 'a', '1'), ('b', 'b', '2')")
        assert cl_mod._scored_source_has_multiple_datasets(con, "sp_2row") is True

        pq_1 = tmp_path / "sp1.parquet"
        pq_2 = tmp_path / "sp2.parquet"
        con.execute(f"COPY sp_1ds TO '{pq_1.as_posix()}' (FORMAT PARQUET)")
        con.execute(f"COPY sp_2row TO '{pq_2.as_posix()}' (FORMAT PARQUET)")
        assert cl_mod._scored_source_has_multiple_datasets(con, f"read_parquet('{pq_1.as_posix()}')") is False
        assert cl_mod._scored_source_has_multiple_datasets(con, f"read_parquet('{pq_2.as_posix()}')") is True
        assert cl_mod.scored_pair_info(con, False, scored_src=f"read_parquet('{pq_2.as_posix()}')") is not None

        con.execute("CREATE TABLE cl_plain (cluster_id VARCHAR, unique_id VARCHAR)")
        assert cl_mod.is_multisource_clusters(con, "cl_plain", None, scored_src="sp_2row") is True
        assert (
            cl_mod.is_multisource_clusters(
                con, "cl_plain", {"sources": [{"name": "a"}, {"name": "b"}], "link_mode": "link_only"}
            )
            is True
        )
        assert (
            cl_mod.is_multisource_clusters(con, "cl_plain", {"sources": [{"name": "a"}], "link_mode": "link_only"})
            is False
        )
        assert (
            cl_mod.is_multisource_clusters(con, "cl_plain", {"link_mode": "dedupe_only"}, scored_src="sp_2row") is False
        )

        sp_nocomp = cl_mod.scored_pair_info(con, False, scored_src="sp_2row")
        assert sp_nocomp is not None
        assert sp_nocomp[2].startswith("CAST(")
        sp_miss_r = cl_mod.scored_pair_info(con, True, scored_src="sp_1col")
        assert sp_miss_r is not None
        assert sp_miss_r[2].startswith("CAST(")
    finally:
        con.close()


def test_clusters_thresholds_retry_and_excel_bounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify cluster export retries, threshold lookup, weight view guards, and Excel row bounds."""
    import sqlite3

    import fused_engine.export.clusters as cl_mod

    with ProjectStore(tmp_path / "proj_cl_opts") as st:
        st.initialize_layout("ClOpts")
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, name VARCHAR)")
        con.execute("INSERT INTO clusters VALUES ('c1', '1', 'Alice'), ('c2', '2', 'Bob'), ('c3', '3', 'Cara')")
        con.execute(
            "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)"
        )
        con.execute("INSERT INTO scored_pairs VALUES ('SRC_A', '1', 'SRC_B', '2', 3.0)")
        st.write_config({**st.read_config(), "sources": [{"name": "src_a"}, {"name": "src_b"}]})

        assert cl_mod._lookup_export_model_threshold(st, "", None) == (None, 0.0)
        assert cl_mod._resolve_export_clusters_table(con, "bad;drop") is None

        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    ModelVersion(version="v0001", kind="em", threshold_weight=1.5, applied=True),
                    Job(id="j_cl_r", kind="export", status="running"),
                ]
            )
            s.commit()

        orig_sess = st.get_sqlite_session
        calls = {"n": 0}

        def _flaky_sess() -> Any:
            calls["n"] += 1
            if calls["n"] in (1, 3):
                raise sqlite3.OperationalError("database is locked")
            return orig_sess()

        monkeypatch.setattr(st, "get_sqlite_session", _flaky_sess)
        assert cl_mod._lookup_export_model_threshold(st, "", "") == ("v0001", 1.5)
        assert cl_mod._lookup_export_model_threshold(st, "missing", "missing") == (None, 0.0)
        cl_mod._save_export_resolved_path(st, "j_cl_r", st.project_dir / "exports" / "r.csv")
        monkeypatch.setattr(st, "get_sqlite_session", orig_sess)

        v_low = cl_mod._create_weighted_clusters_export_view(con, st, "clusters", "  ")
        assert v_low is not None
        assert su.describe_cols(con, v_low)[-3:] == ["min_weight", "max_weight", "mean_weight"]
        su.drop_rel(con, v_low)
        assert cl_mod._create_weighted_clusters_export_view(con, None, "clusters", "v_missing") is not None

        con.execute("CREATE TABLE w3 (min_weight DOUBLE, max_weight DOUBLE, mean_weight DOUBLE)")
        con.execute(
            "CREATE TABLE w5 (cluster_id VARCHAR, unique_id VARCHAR, min_weight DOUBLE, max_weight DOUBLE, mean_weight DOUBLE)"
        )
        assert cl_mod._create_weighted_clusters_export_view(con, st, "w3", None) is None
        assert cl_mod._create_weighted_clusters_export_view(con, st, "w5", None) is None

        monkeypatch.setattr(cl_mod, "EXCEL_MAX_DATA_ROWS", 3)
        assert (
            cl_mod._check_excel_cluster_row_limit(con, "clusters", {"format": "csv", "export_type": "pairs"}) is False
        )
        assert cl_mod._check_excel_cluster_row_limit(con, "clusters", {"format": "xlsx"}) is True


def test_clusters_export_dispatch_non_interned_and_param_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify non-interned export_type dispatch, single destination validation, default mi=20, and param cleanup."""
    import json

    import fused_engine.export.clusters as cl_mod
    import fused_engine.export.core as core_mod

    with ProjectStore(tmp_path / "proj_cl_disp") as st:
        st.initialize_layout("ClDisp")
        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, name VARCHAR)")
        con.execute("INSERT INTO clusters VALUES ('c1', '1', 'Alice'), ('c2', '2', 'Bob')")

        res_calls: list[Any] = []
        orig_res = core_mod.resolve_export_destination

        def _spy_res(p: Any, store: Any, **kw: Any) -> Path:
            res_calls.append(p)
            return orig_res(p, store, **kw)

        monkeypatch.setattr(cl_mod, "resolve_export_destination", _spy_res)
        out_mi = cl_mod.run_export_job(
            JobContext(
                "j_mi20",
                "export",
                {"export_type": "".join(["posterior_", "mi"]), "format": "parquet", "destination_path": "mi20.parquet"},
                st,
                threading.Event(),
            )
        )
        assert len(res_calls) == 1
        pooled = json.loads(out_mi.with_name(f"{out_mi.name}.rubin_pooled.json").read_text(encoding="utf-8"))
        assert pooled["m_imputations"] == 20

        out_g = cl_mod.run_export_job(
            JobContext(
                "j_g_nonint",
                "export",
                {"export_type": "".join(["golden_", "records"]), "format": "csv", "destination_path": "g_nonint.csv"},
                st,
                threading.Event(),
            )
        )
        assert out_g.is_file()
        assert not any(str(r[0]).startswith("_fuse_golden_") for r in con.execute("SHOW TABLES").fetchall())

        out_lbl = cl_mod.run_export_job(
            JobContext(
                "j_lbl",
                "export",
                {"export_type": "".join(["lab", "els"]), "format": "csv", "destination_path": "lbl.csv"},
                st,
                threading.Event(),
            )
        )
        assert out_lbl.is_file()

        orig_p = {"export_type": "clusters", "format": "csv", "destination_path": "cl.csv"}
        ctx_cl = JobContext("j_cl_csv", "export", orig_p, st, threading.Event())
        assert cl_mod.execute_clusters_export_job(ctx_cl).is_file()
        assert ctx_cl.params == orig_p


def test_clusters_and_labels_extra_dispatch_paths(tmp_path: Path) -> None:
    """Verify labels row materialization, versioned pair export, invalid format error, and missing clusters view prep."""
    import fused_engine.export.clusters as cl_mod

    with ProjectStore(tmp_path / "proj_cl_extra") as st:
        st.initialize_layout("ClExtra")
        with st.get_sqlite_session() as s:
            s.add(LabelSet(id="ls_1", name="main", kind="manual"))
            s.flush()
            s.add(
                Label(
                    id="lbl_1",
                    label_set_id="ls_1",
                    uid_l="1",
                    src_l="a",
                    uid_r="2",
                    src_r="b",
                    clerical_match_score=1.0,
                    reviewer="tester",
                    queue_source="manual",
                    scores_visible=True,
                )
            )
            s.commit()

        out_lbl = cl_mod.run_export_job(
            JobContext(
                "j_lbl_row",
                "export",
                {"export_type": "labels", "format": "csv", "destination_path": "lbl_rows.csv"},
                st,
                threading.Event(),
            )
        )
        assert "tester" in out_lbl.read_text(encoding="utf-8")

        con = st.get_duckdb_connection()
        assert cl_mod.scored_pair_info(con, True, scored_src="") is None
        assert cl_mod.scored_pair_info(con, True, scored_src="missing_sp") is None
        assert cl_mod._prepare_clusters_export_view(con, st, {}, None) == (None, False)

        con.execute("CREATE TABLE scored_v0001 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")
        con.execute("INSERT INTO scored_v0001 VALUES ('1', '2', 2.0)")
        out_pairs = cl_mod.run_export_job(
            JobContext(
                "j_pairs",
                "export",
                {"export_type": "pairs", "model_version": "v0001", "format": "tsv", "destination_path": "pairs.tsv"},
                st,
                threading.Event(),
            )
        )
        assert "\t" in out_pairs.read_text(encoding="utf-8")

        with pytest.raises(ValueError, match="No scored table found"):
            cl_mod.run_export_job(
                JobContext(
                    "j_pairs_miss",
                    "export",
                    {"export_type": "pairs", "model_version": "v9999", "format": "csv", "destination_path": "p2.csv"},
                    st,
                    threading.Event(),
                )
            )
        with pytest.raises(ValueError, match="Unsupported export format"):
            cl_mod.run_export_job(
                JobContext(
                    "j_bad_fmt",
                    "export",
                    {"export_type": "labels", "format": "xml", "destination_path": "bad.xml"},
                    st,
                    threading.Event(),
                )
            )

        con.execute("CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR, name VARCHAR)")
        con.execute("INSERT INTO clusters VALUES ('c1', '1', 'Alice')")
        out_exec_g = cl_mod.execute_clusters_export_job(
            JobContext(
                "j_exec_g",
                "export",
                {"export_type": "golden_records", "format": "csv", "destination_path": "exec_g.csv"},
                st,
                threading.Event(),
            )
        )
        assert out_exec_g.is_file()


def test_clusters_views_and_retry_mutant_kills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill remaining clusters.py mutants in scored_pair_info, threshold lookup, retries, and weighted view resolution."""
    import sqlite3

    import fused_engine.export.clusters as cl_mod
    import fused_engine.export.core as core_mod

    con_mem = duckdb.connect(":memory:")
    try:
        con_mem.execute(
            "CREATE TABLE sp_only2 (source_dataset_l VARCHAR, source_dataset_r VARCHAR); INSERT INTO sp_only2 VALUES ('a', 'b')"
        )
        assert cl_mod._scored_source_has_multiple_datasets(con_mem, "sp_only2") is True

        con_mem.execute("CREATE TABLE sp_kw (unique_id_l VARCHAR, unique_id_r VARCHAR)")
        assert cl_mod.scored_pair_info(con=con_mem, use_composite=False, scored_src="sp_kw") is not None
        assert cl_mod._resolve_export_clusters_table(con_mem, "v9999") is None
    finally:
        con_mem.close()

    with ProjectStore(tmp_path / "proj_kill_cl") as st:
        st.initialize_layout("KillCl")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE clusters (cluster_id VARCHAR, person_id VARCHAR); INSERT INTO clusters VALUES ('c1', 'SRC_A:1'), ('c1', 'SRC_B:2')"
        )
        con.execute(
            "CREATE TABLE scored_v0001 (source_dataset_l VARCHAR, unique_id_l VARCHAR, person_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, person_id_r VARCHAR, match_weight DOUBLE)"
        )
        con.execute("INSERT INTO scored_v0001 VALUES ('SRC_A', '99', '1', 'SRC_B', '99', '2', 3.0)")
        st.write_config(
            {
                **st.read_config(),
                "link_mode": "link_only",
                "active_model_version": "v0002",
                "sources": [{"name": "src_a"}, {"name": "src_b"}],
            }
        )

        with st.get_sqlite_session() as s:
            s.add_all(
                [
                    ModelVersion(version="v0001", kind="em", threshold_weight=1.5, applied=True),
                    ModelVersion(version="v0002", kind="em", threshold_weight=5.0, applied=False),
                    Job(id="j_retry_save", kind="export", status="running"),
                    Synonym(
                        id="syn_glob",
                        category="org",
                        term="glob_term",
                        canonical="G",
                        variants_json=[],
                        scope="global",
                        created_at=datetime.now(UTC),
                    ),
                ]
            )
            s.commit()

        assert core_mod.collect_lineage_libraries(st, {}) == []
        assert cl_mod._lookup_export_model_threshold(st, "v0001", "v0001") == ("v0001", 1.5)

        orig_sess = st.get_sqlite_session
        save_calls = {"n": 0}

        def _flaky_save_sess() -> Any:
            save_calls["n"] += 1
            if save_calls["n"] == 1:
                raise sqlite3.OperationalError("database is locked")
            return orig_sess()

        monkeypatch.setattr(st, "get_sqlite_session", _flaky_save_sess)
        cl_mod._save_export_resolved_path(st, "j_retry_save", st.project_dir / "exports" / "saved.csv")
        monkeypatch.undo()
        assert save_calls["n"] == 2

        for mv, expected_w in ((None, None), ("v0001", 3.0), ("v0002", None)):
            v_w = cl_mod._create_weighted_clusters_export_view(con, st, "clusters", mv)
            assert v_w is not None
            assert con.execute(f"SELECT min_weight FROM {v_w}").fetchone() == (expected_w,)
            su.drop_rel(con, v_w)


def test_clusters_excel_dispatch_and_core_mutant_kills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill remaining clusters.py and core.py mutants in excel limits, prevalidated_dest, view cleanup, and traversal/part guards."""
    import ntpath
    from pathlib import PurePosixPath
    from types import SimpleNamespace
    from typing import cast

    import fused_engine.export.clusters as cl_mod
    import fused_engine.export.core as core_mod

    with ProjectStore(tmp_path / "proj_kill_core") as st:
        st.initialize_layout("KillCore")
        con = st.get_duckdb_connection()
        con.execute(
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c1', '1'), ('c2', '2')"
        )
        with st.get_sqlite_session() as s:
            s.add(Job(id="j_cl_once", kind="export", status="running"))
            s.commit()

        assert (
            cl_mod._check_excel_cluster_row_limit(
                con, "clusters", {"format": "csv", "export_type": "".join(["ex", "cel"])}
            )
            is True
        )
        assert cl_mod._check_excel_cluster_row_limit(con, "clusters", {"format": "csv", "export_type": "abc"}) is False
        monkeypatch.setattr(export_mod, "EXCEL_MAX_DATA_ROWS", 2)
        assert cl_mod._check_excel_cluster_row_limit(con, "clusters", {"format": "xlsx"}) is True

        monkeypatch.setattr(export_mod, "EXCEL_MAX_DATA_ROWS", 0)
        with pytest.raises(ValueError, match="EXCEL_ROW_LIMIT_EXCEEDED"):
            cl_mod._prepare_clusters_export_view(
                con, st, {"format": "xlsx", "where_clause": "min_weight IS NULL"}, None
            )
        monkeypatch.undo()
        for (vn,) in con.execute(
            "SELECT view_name FROM duckdb_views() WHERE view_name LIKE '_fused_exp_clusters_%'"
        ).fetchall():
            su.drop_rel(con, vn)

        dest_calls: list[Any] = []
        orig_res_dest = core_mod.resolve_export_destination

        def _spy_res_dest(p: Any, store: Any, **kw: Any) -> Path:
            dest_calls.append(p)
            return orig_res_dest(p, store, **kw)

        monkeypatch.setattr(core_mod, "resolve_export_destination", _spy_res_dest)
        out_cl = cl_mod.execute_clusters_export_job(
            JobContext(
                "j_cl_once", "export", {"format": "csv", "destination_path": "cl_once.csv"}, st, threading.Event()
            )
        )
        monkeypatch.undo()
        assert out_cl.is_file()
        assert dest_calls == []
        assert (
            con.execute("SELECT view_name FROM duckdb_views() WHERE view_name LIKE '_fused_exp_clusters_%'").fetchall()
            == []
        )

        with pytest.raises(ValueError, match="traversal"):
            core_mod._check_export_traversal("foo\\..\\bar.csv", cast("Path", PurePosixPath("foo\\..\\bar.csv")))
        with pytest.raises(ValueError, match="Invalid export filename"):
            core_mod._validate_export_parts("sub/..", Path("sub/.."), ())
        monkeypatch.setattr(ntpath, "isabs", lambda _p: True)
        monkeypatch.setattr(core_mod, "os", SimpleNamespace(name="mac", sep=os.sep, path=os.path))
        assert (
            core_mod._resolve_disk_store_export("/abs/x.csv", Path("rel_mac/x.csv"), st)
            == (st.project_dir / "exports" / "rel_mac" / "x.csv").resolve()
        )
