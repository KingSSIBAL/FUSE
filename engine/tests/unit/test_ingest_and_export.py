"""Unit tests for CSV/XLSX/Parquet ingest & export, BOM/charset/OLE2 guards, OWASP sanitization, G-15 row cap, and presets."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
import threading
import zipfile
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fused_engine import sqlutil as su
from fused_engine.errors import FuseProblemError
from fused_engine.export import (
    EXCEL_MAX_DATA_ROWS,
    export_to_csv,
    export_to_excel,
    export_to_parquet,
    resolve_export_destination,
    run_export_job,
    sanitize_sheet_name,
    write_guild_lineage_json,
)
from fused_engine.ingest import (
    OLE2_MAGIC,
    PARQUET_MAGIC,
    CorruptedFileError,
    EmptyFileError,
    IngestPipeline,
    IngestSourceResult,
    LegacyExcelFormatError,
    SheetNotFoundError,
    SourceFormat,
    UnsupportedFormatError,
    _resolve_preview_ref,
    _snapshot_existing_parquet,
    _transcode_utf16be_to_utf8,
    build_read_sql,
    build_source_view_select_sql,
    detect_file_format,
    ensure_excel_extension,
    get_effective_sources_dir,
    get_source_preview,
    get_xlsx_sheets,
    inspect_source,
    invalidate_source_caches,
    maybe_transcode_csv,
    open_source_sql,
    register_source_view,
    resolve_target_source,
    resolve_unique_id_col,
    run_ingest_job,
    sanitize_column_name,
    sanitize_column_names,
    sniff_csv_charset,
    validate_local_file_path,
    validate_unique_id_column,
)
from fused_engine.jobs.context import JobCancelledException, JobContext
from fused_engine.presets import _BUNDLED_DATASETS, _PRESET_CONFIGS
from fused_engine.profile import ColumnProfile, ensure_profile_table, get_column_profile_cache, save_column_profile
from fused_engine.schemas import JunkStats
from fused_engine.storage.models import Job, Label, LabelSet, ModelVersion, Synonym
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


def test_bom_stripping_charset_sniffing_ole2_rejection_and_presets(tmp_path: Path) -> None:
    """Verify UTF-8 BOM stripping, 64 KB UTF-8/UTF-16/cp1252 sniffing, legacy .xls OLE2 rejection, and 5 presets."""
    required_presets = {"fake_1000", "febrl3", "febrl4", "historical_50k", "transactions_origin_destination"}
    assert required_presets <= {d.name for d in _BUNDLED_DATASETS}
    assert all(d.has_ground_truth and _PRESET_CONFIGS[d.name]["truth_col"] == "cluster" for d in _BUNDLED_DATASETS)
    assert sanitize_column_names(["id", "id", "ID", '"\ufefffirst name"', ""]) == [
        "id",
        "id_2",
        "ID_3",
        "first name",
        "column_4",
    ]

    charset_cases: list[tuple[str, bytes, tuple[str, ...]]] = [
        ("u8.csv", "id,name\n1,Hélène\n".encode(), ("utf-8",)),
        ("bnd.csv", b"a" * 65535 + "é\n".encode(), ("utf-8",)),
        ("bom.csv", b"\xef\xbb\xbfid,name\n1,Alice\n", ("utf-8-sig",)),
        ("u16l.csv", b"\xff\xfe" + "id,name\n1,Alice\n".encode("utf-16-le"), ("utf-16le",)),
        ("u16b.csv", ("id,name\n1,Alice\n2,Bob\n" * 4).encode("utf-16-be"), ("utf-16be",)),
        ("cp.csv", "id,name,amt\n1,José François,“€100”\n".encode("cp1252"), ("cp1252",)),
    ]
    for fname, payload, allowed in charset_cases:
        fpath = tmp_path / fname
        fpath.write_bytes(payload)
        assert sniff_csv_charset(fpath) in allowed

    for bad_name in ("legacy.xls", "disguised.xlsx"):
        ole2 = tmp_path / bad_name
        ole2.write_bytes(OLE2_MAGIC + b"\x00" * 64)
        with pytest.raises(LegacyExcelFormatError):
            detect_file_format(ole2)


def test_ingest_preview_cp1252_and_atomic_snapshot_rollback(tmp_path: Path) -> None:
    """Verify BOM preview truncation, cp1252/ISO-8859-1 ingest, and atomic backup rollback on failure."""
    cp_csv = tmp_path / "cp.csv"
    cp_csv.write_bytes("id,name,amt\n1,José François,“€100”\n".encode("cp1252"))
    lat_csv = tmp_path / "lat.csv"
    lat_csv.write_bytes("id,name\n1,café\n".encode("latin-1"))

    with ProjectStore(tmp_path / "p_ing") as st:
        st.initialize_layout("Ingest Test")
        pq.write_table(
            pa.table({"\ufeffuser_id": [1, 2], "name": ["\ufeffAlice", "Bob"], "bio": ["x" * 2500, "ok"]}),
            str(st.sources_dir / "users.parquet"),
        )
        pv = get_source_preview(st, "users", limit=10, offset=0)
        assert "user_id" in pv.columns
        assert "\ufeffuser_id" not in pv.columns
        assert pv.rows[0]["name"] == "Alice"
        bio = pv.rows[0]["bio"]
        assert isinstance(bio, str)
        assert len(bio) == 1000

        pipe = IngestPipeline(st)
        c1 = tmp_path / "v1.csv"
        c2 = tmp_path / "v2.csv"
        c1.write_bytes(b"\xef\xbb\xbfid,val\n1,a\n2,b\n")
        c2.write_text("id,val\n10,x\n20,y\n30,z\n", encoding="utf-8")
        assert pipe.ingest_source("data", c1, unique_id_col="id").row_count == 2
        orig_bytes = (st.sources_dir / "data.parquet").read_bytes()

        with (
            patch("fused_engine.ingest.register_source_view", side_effect=RuntimeError("view_fail")),
            pytest.raises(RuntimeError, match="view_fail"),
        ):
            pipe.ingest_source("data", c2, unique_id_col="id")
        assert (st.sources_dir / "data.parquet").read_bytes() == orig_bytes
        assert list(st.sources_dir.glob("*.tmp*")) + list(st.sources_dir.glob("*.bak*")) == []

        assert get_source_preview(st, file_path=cp_csv, limit=10, offset=0).rows == [
            {"id": 1, "name": "José François", "amt": "“€100”"}
        ]
        assert pipe.ingest_source("cp_src", cp_csv, unique_id_col="id").row_count == 1
        assert inspect_source(st.get_duckdb_connection(), lat_csv, encoding="ISO-8859-1")[1] == ["id", "name"]
        with pytest.raises(RuntimeError, match="abort_csv"):
            _transcode_utf16be_to_utf8(
                cp_csv,
                tmp_path / "aborted.csv",
                encoding="cp1252",
                check_cancelled=lambda: (_ for _ in ()).throw(RuntimeError("abort_csv")),
            )

        with (
            patch("fused_engine.ingest.os.link", side_effect=OSError(17, "EXDEV")),
            patch("fused_engine.ingest.shutil.copyfile", side_effect=OSError(28, "disk_full")),
            pytest.raises(OSError, match="disk_full"),
        ):
            pipe.ingest_source("data", c2, unique_id_col="id")
        assert (st.sources_dir / "data.parquet").read_bytes() == orig_bytes
        assert st.get_duckdb_connection().execute('SELECT COUNT(*) FROM "src_data"').fetchone() == (2,)

    ex = tmp_path / "snap.parquet"
    ex.write_bytes(b"pq-v1")
    with patch("fused_engine.ingest.os.link", side_effect=OSError(17, "EXDEV")):
        bak = _snapshot_existing_parquet(ex, tmp_path, "snap")
        assert bak.read_bytes() == b"pq-v1"
        bak.unlink()

    def _partial_copy(_src: Path, dst: Path) -> Path:
        dst.write_bytes(b"half")
        raise OSError(28, "ENOSPC")

    with (
        patch("fused_engine.ingest.os.link", side_effect=OSError(17, "EXDEV")),
        patch("fused_engine.ingest.shutil.copyfile", side_effect=_partial_copy),
        pytest.raises(OSError, match="ENOSPC"),
    ):
        _snapshot_existing_parquet(ex, tmp_path, "snap")
    assert list(tmp_path.glob("*.bak*")) == []


def test_resolve_preview_ref_ensures_excel_extension_for_xlsx(tmp_path: Path) -> None:
    """Verify _resolve_preview_ref calls ensure_excel_extension when format is XLSX."""
    xlsx_file = tmp_path / "mock_unmounted.xlsx"
    xlsx_file.write_bytes(b"PK\x03\x04" + b"\x00" * 64)

    with ProjectStore(tmp_path / "p_xlsx") as st:
        st.initialize_layout("XLSX Preview Guard")
        st.write_config({"sources": [{"name": "mock_xlsx", "file_path": str(xlsx_file)}]})
        con = duckdb.connect(":memory:")
        try:
            with patch("fused_engine.ingest.ensure_excel_extension") as mock_ensure:
                ref = _resolve_preview_ref(st, con, "mock_xlsx")
                assert ref is not None
                assert "read_xlsx" in ref
                mock_ensure.assert_called_once_with(con)
        finally:
            con.close()


def test_owasp_formula_sanitization_excel_row_cap_and_path_traversal(tmp_path: Path) -> None:
    """Verify F-04/M-01 OWASP formula sanitization (=, +, -, @, \\t, \\n, \\r), G-15 >1,048,575 Excel row cap, and H-01 export confinement."""
    assert EXCEL_MAX_DATA_ROWS == 1_048_575
    assert sanitize_sheet_name("Sales/Q1:2024*Report?[UK]") == "Sales_Q1_2024_Report__UK_"
    assert sanitize_sheet_name("A" * 50) == "A" * 31
    assert sanitize_sheet_name("'''") == "Sheet"

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE sc (id INT, f VARCHAR); INSERT INTO sc VALUES (1,'=SUM(A1)'),(2,'+cmd'),(3,'-123'),(4,'@mac'),(5,'\tcmd'),(6,'\rcmd'),(7,'Ok'),(8,'\n=lf'); CREATE VIEW big_v AS SELECT 1 AS id FROM range(1048576);"
        )
        csv_p = tmp_path / "san.csv"
        export_to_csv(csv_p, con=con, table_name="sc", sanitize_formulas=True)
        csv_txt = csv_p.read_text(encoding="utf-8")
        assert all(tok in csv_txt for tok in ("'=SUM(A1)", "'+cmd", "'-123", "'@mac", "'\tcmd", "'\n=lf", "Ok"))

        xlsx_p = export_to_excel(
            tmp_path / "exports" / "out.xlsx", con=con, table_name="sc", sheet_name="Export", sanitize_formulas=True
        )
        with zipfile.ZipFile(xlsx_p, "r") as zf:
            xml = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
            assert 't="inlineStr"' in xml
            assert "&apos;=SUM(A1)" in xml or "'=SUM(A1)" in xml

        with pytest.raises(ValueError, match="EXCEL_ROW_LIMIT_EXCEEDED"):
            export_to_excel(tmp_path / "too_big.xlsx", con=con, table_name="big_v", sheet_name="Export")

        pq_p = tmp_path / "out.parquet"
        export_to_parquet(pq_p, con=con, table_name="sc")
        assert con.execute(f"SELECT COUNT(*) FROM read_parquet('{pq_p.as_posix()}')").fetchone() == (8,)
    finally:
        con.close()

    with ProjectStore(tmp_path / "proj_exp") as st:
        exp_dir = (tmp_path / "proj_exp" / "exports").resolve()
        assert resolve_export_destination("secret.csv", st) == exp_dir / "secret.csv"
        with pytest.raises(ValueError, match="traversal"):
            resolve_export_destination("../../secret.csv", st)
        ext_xlsx = tmp_path / "outside" / "ok.xlsx"
        assert resolve_export_destination(ext_xlsx, st) == ext_xlsx.resolve()
        with pytest.raises(ValueError, match="exports/"):
            resolve_export_destination(tmp_path / "proj_exp" / "custom" / "v.parquet", st)

    lin = write_guild_lineage_json(tmp_path / "lin.xlsx")
    assert json.loads(lin.read_text(encoding="utf-8"))["standard"] == "GUILD"


def test_export_destination_sheet_name_and_error_guards(tmp_path: Path) -> None:
    """Verify resolve_export_destination, sanitize_sheet_name edge cases, and _run_export input validation."""
    assert sanitize_sheet_name("") == "Sheet"
    assert sanitize_sheet_name("'abc'") == "abc"
    assert sanitize_sheet_name(("b" * 30) + "'c") == "b" * 30

    for bad_dest in ("", "   ", ".", "..", "bad<file>.csv", "a*b.csv", "CON", "con.csv", "NUL.xlsx", "LPT1"):
        with pytest.raises(ValueError, match=r"Destination path|Invalid export filename|Reserved Windows device"):
            resolve_export_destination(bad_dest, None)

    in_mem_store = SimpleNamespace(project_dir=tmp_path / "proj", in_memory=True)
    default_mem_store = SimpleNamespace(project_dir=tmp_path / "proj_def")
    outside = tmp_path / "anywhere" / "nested" / "out.csv"
    assert resolve_export_destination(outside, in_mem_store) == outside.resolve()  # type: ignore[arg-type]
    assert resolve_export_destination(outside, default_mem_store) == outside.resolve()  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="exports/"):
        resolve_export_destination(tmp_path / "proj_def" / "root_leak.csv", default_mem_store)  # type: ignore[arg-type]
    assert outside.parent.is_dir()

    with ProjectStore(tmp_path / "proj_rel") as st:
        assert (
            resolve_export_destination("plain.csv", st) == (tmp_path / "proj_rel" / "exports" / "plain.csv").resolve()
        )

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE sc (id INT, f VARCHAR); INSERT INTO sc VALUES (1, '=A1')")
        with pytest.raises(ValueError, match="Either store or con"):
            export_to_csv(tmp_path / "no_conn.csv")
        with pytest.raises(ValueError, match="Invalid table name"):
            export_to_csv(tmp_path / "bad_tbl.csv", con=con, table_name="bad-name")
        with pytest.raises(su.ReadOnlySQLViolationError):
            export_to_csv(tmp_path / "bad_where.csv", con=con, table_name="sc", where_clause="1=1; DROP TABLE sc")
    finally:
        con.close()


def test_export_formats_columns_raw_sanitization_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify column subsetting, raw_columns, where filtering, empty clusters schema, non-string columns, and .part cleanup."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE sc (id INT, f VARCHAR, raw_txt VARCHAR, arr VARCHAR[]); INSERT INTO sc VALUES (1, '=SUM(A1)', '=RAW', ['=1']), (2, '+cmd', '@raw', ['=2']), (3, '=SKIP', 's', ['=3'])"
        )
        pipe_csv = tmp_path / "pipe.csv"
        export_to_csv(
            pipe_csv,
            con=con,
            table_name="sc",
            delimiter="|",
            columns=["ID", "f", "raw_txt", "arr"],
            raw_columns=["raw_txt"],
            where_clause="id <= 2",
        )
        txt = pipe_csv.read_text(encoding="utf-8")
        assert "'=SUM(A1)|=RAW|['=1']" in txt
        assert "'+cmd|@raw|['=2']" in txt
        assert "=SKIP" not in txt

        unsan_csv = tmp_path / "unsan.csv"
        export_to_csv(unsan_csv, con=con, table_name="sc", sanitize_formulas=False, where_clause="id = 1")
        assert "\n1,=SUM(A1),=RAW," in unsan_csv.read_text(encoding="utf-8").replace("\r\n", "\n")

        q_xlsx = export_to_excel(
            tmp_path / "quote_sheet.xlsx",
            con=con,
            table_name="sc",
            sheet_name="O'Brien",
            where_clause="id = 1",
            skip_excel_count_check=True,
        )
        with zipfile.ZipFile(q_xlsx, "r") as zf:
            assert "O&apos;Brien" in zf.read("xl/workbook.xml").decode("utf-8")

        pq_snappy = export_to_parquet(
            tmp_path / "snappy.parquet", con=con, table_name="sc", compression="SNAPPY", row_group_size=2
        )
        assert pq.read_metadata(pq_snappy).num_rows == 3
        assert con.execute(f"SELECT f FROM read_parquet('{pq_snappy.as_posix()}') ORDER BY id LIMIT 1").fetchone() == (
            "=SUM(A1)",
        )

        con.execute("CREATE VIEW big_v AS SELECT 1 AS id FROM range(1048576)")
        big_pq = export_to_parquet(tmp_path / "big_v.parquet", con=con, table_name="big_v")
        assert pq.read_metadata(big_pq).num_rows == 1_048_576

        empty_custom = tmp_path / "empty_clusters.csv"
        export_to_csv(empty_custom, con=con, table_name="".join(["clu", "sters"]), columns=["cid", "uid"])
        assert empty_custom.read_text(encoding="utf-8").splitlines() == ["cid,uid"]

        empty_default = tmp_path / "empty_default.csv"
        export_to_csv(empty_default, con=con, table_name="clusters")
        assert empty_default.read_text(encoding="utf-8").splitlines() == ["cluster_id,unique_id"]

        for missing_tbl in ("audit", "zzz"):
            with pytest.raises(duckdb.CatalogException):
                export_to_csv(tmp_path / f"{missing_tbl}.csv", con=con, table_name=missing_tbl)

        con.execute(
            "CREATE TABLE clusters (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters VALUES ('c9', 'u9')"
        )
        real_clusters = tmp_path / "real_clusters.csv"
        export_to_csv(real_clusters, con=con, table_name="clusters")
        assert "c9,u9" in real_clusters.read_text(encoding="utf-8")

        default_san_xlsx = export_to_excel(
            tmp_path / "default_san.xlsx", con=con, table_name="sc", where_clause="id = 1"
        )
        with zipfile.ZipFile(default_san_xlsx, "r") as zf:
            xml_san = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
            assert "&apos;=SUM(A1)" in xml_san or "'=SUM(A1)" in xml_san

        monkeypatch.setattr(su, "replace_atomic", lambda *_a: (_ for _ in ()).throw(OSError("disk full")))
        fail_csv = tmp_path / "fail_part.csv"
        with pytest.raises(OSError, match="disk full"):
            export_to_csv(fail_csv, con=con, table_name="sc")
        assert not (tmp_path / "fail_part.csv.part").exists()
    finally:
        con.close()


def _seed_export_project(st: ProjectStore) -> None:
    st.initialize_layout("Export Job")
    st.write_config(
        {
            **st.read_config(),
            "name": "GuildProj",
            "link_mode": "link_only",
            "active_model_version": "v0001",
            "libraries": [
                {"category": "city", "term": "nyc", "canonical": "new york", "scope": "global"},
                {"category": "title", "term": "dr", "canonical": "doctor_cfg", "scope": "project"},
            ],
        }
    )
    with st.get_sqlite_session() as sess:
        sess.add(
            Synonym(
                id="syn1", category="title", term="dr", canonical="doctor_proj", variants_json=["doc"], scope="project"
            )
        )
        sess.add(
            Synonym(id="syn2", category="title", term="mr", canonical="mister", variants_json=None, scope="project")
        )
        sess.add(
            Synonym(
                id="syn_glob", category="city", term="la", canonical="los angeles", variants_json=None, scope="global"
            )
        )
        sess.add_all(
            [
                ModelVersion(version="v0001", kind="em", seed=11, applied=True),
                ModelVersion(version="v0002", kind="em", seed=99, applied=False),
            ]
        )
        sess.add(LabelSet(id="ls1", name="default", kind="clerical"))
        sess.flush()
        sess.add_all(
            [
                Label(
                    id="lb1",
                    label_set_id="ls1",
                    uid_l="1",
                    src_l="a",
                    uid_r="2",
                    src_r="b",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="band",
                    scores_visible=True,
                    note="=match",
                ),
                Label(
                    id="lb2",
                    label_set_id="ls1",
                    uid_l="3",
                    src_l="a",
                    uid_r="4",
                    src_r="b",
                    clerical_match_score=None,
                    reviewer="u",
                    queue_source="band",
                    scores_visible=False,
                    note=None,
                ),
            ]
        )
        sess.add_all(
            [
                Job(id="j_lbl", kind="export", status="running", params_json={"keep": 1}),
                Job(id="j_prs", kind="export", status="running", params_json={}),
            ]
        )
        sess.commit()

    con = st.get_duckdb_connection()
    con.execute("CREATE TABLE a_tbl (id INT, val VARCHAR); INSERT INTO a_tbl VALUES (1, '=A')")
    con.execute("CREATE TABLE zzz_tbl (z VARCHAR); INSERT INTO zzz_tbl VALUES ('z1')")
    con.execute(
        "CREATE TABLE clusters_v0002 (cluster_id VARCHAR, unique_id VARCHAR); INSERT INTO clusters_v0002 VALUES ('c1', '=u1')"
    )
    con.execute(
        "CREATE TABLE scored_v0002 (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_v0002 VALUES ('1', '2', 4.5)"
    )


def test_export_lineage_and_labels_tsv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify GUILD lineage snapshots, SQLite label export to TSV, store-only cursor handling, and lineage tmp cleanup."""
    with ProjectStore(tmp_path / "p_exp_lbl") as st:
        _seed_export_project(st)

        lin_p = write_guild_lineage_json(
            tmp_path / "guild.csv", store=st, metadata={"custom_tag": "ok"}, model_version="v0002"
        )
        lin_raw = lin_p.read_text(encoding="utf-8")
        assert lin_raw.splitlines()[1].startswith('  "schema_version"')
        lin = json.loads(lin_raw)
        assert (lin["project_name"], lin["link_mode"], lin["active_model_version"], lin["seed"], lin["custom_tag"]) == (
            "GuildProj",
            "link_only",
            "v0002",
            99,
            "ok",
        )
        assert {(e["category"], e["term"]): (e["canonical"], e.get("variants")) for e in lin["libraries_snapshot"]} == {
            ("title", "dr"): ("doctor_proj", ["doc"]),
            ("title", "mr"): ("mister", []),
            ("city", "nyc"): ("new york", None),
        }

        lin_default = json.loads(
            write_guild_lineage_json(tmp_path / "guild_def.csv", store=st).read_text(encoding="utf-8")
        )
        assert (lin_default["active_model_version"], lin_default["seed"]) == ("v0001", 11)

        with pytest.raises(TypeError):
            write_guild_lineage_json(tmp_path / "bad_meta.csv", store=st, metadata={"bad": object()})

        ctx_lbl = JobContext(
            "j_lbl",
            "export",
            {"destination_path": "lbls.tsv", "export_type": "".join(["lab", "els"]), "format": "tsv"},
            st,
            threading.Event(),
        )
        progress_mock = MagicMock()
        monkeypatch.setattr(ctx_lbl, "report_progress", progress_mock)
        lbl_out = run_export_job(ctx_lbl)
        lbl_txt = lbl_out.read_text(encoding="utf-8")
        assert "1\t" in lbl_txt
        assert "'=match" in lbl_txt
        assert lbl_out.with_name("lbls.tsv.lineage.json").is_file()
        assert st.get_stage_state()["export"]["status"] == "done"
        assert [c.args for c in progress_mock.call_args_list] == [(0, 100), (30, 100), (100, 100)]
        assert [
            r[0]
            for r in st.get_duckdb_connection()
            .execute(
                "SELECT table_name FROM information_schema.tables WHERE starts_with(table_name, '_fuse_export_labels_')"
            )
            .fetchall()
        ] == []
        with st.get_sqlite_session() as sess:
            job_row = sess.get(Job, "j_lbl")
            assert job_row is not None
            assert job_row.params_json == {"keep": 1, "resolved_path": str(lbl_out)}

        monkeypatch.setattr(su, "replace_atomic", lambda *_a: (_ for _ in ()).throw(OSError("lin fail")))
        with pytest.raises(OSError, match="lin fail"):
            write_guild_lineage_json(tmp_path / "fail_lin.csv", store=st)
        assert not (tmp_path / "fail_lin.csv.lineage.json.tmp").exists()


def test_run_export_job_versioned_targets_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify run_export_job versioned pairs/clusters resolution, XLSX/Parquet/CSV dispatch, and error paths."""
    with ProjectStore(tmp_path / "p_exp_ver") as st:
        _seed_export_project(st)

        prs_out = run_export_job(
            JobContext(
                "j_prs",
                "export",
                {
                    "destination_path": "pairs.parquet",
                    "export_type": "".join(["pai", "rs"]),
                    "model_version": "v0002",
                    "format": "parquet",
                },
                st,
                threading.Event(),
            )
        )
        assert pq.read_metadata(prs_out).num_rows == 1

        cls_out = run_export_job(
            JobContext(
                "",
                "export",
                {
                    "destination_path": "cls.xlsx",
                    "export_type": "clusters",
                    "model_version": "v0002",
                    "format": "xlsx",
                    "_excel_count_checked": True,
                },
                st,
                threading.Event(),
            )
        )
        with zipfile.ZipFile(cls_out, "r") as zf:
            xml_cls = zf.read("xl/worksheets/sheet1.xml").decode("utf-8")
            assert "&apos;=u1" in xml_cls or "'=u1" in xml_cls

        ex_out = run_export_job(
            JobContext(
                "",
                "export",
                {
                    "destination_path": "cls2.xlsx",
                    "export_type": "excel",
                    "model_version": "v0002",
                    "format": "parquet",
                },
                st,
                threading.Event(),
            )
        )
        assert zipfile.is_zipfile(ex_out)

        a_out = run_export_job(
            JobContext(
                "",
                "export",
                {"destination_path": "a.csv", "export_type": "a_tbl", "format": "csv"},
                st,
                threading.Event(),
            )
        )
        assert "1,'=A" in a_out.read_text(encoding="utf-8")

        zzz_out = run_export_job(
            JobContext(
                "",
                "export",
                {"destination_path": "zzz.csv", "export_type": "zzz_tbl", "format": "csv"},
                st,
                threading.Event(),
            )
        )
        assert "z1" in zzz_out.read_text(encoding="utf-8")

        monkeypatch.setattr(
            "fused_engine.export.ensure_excel_extension",
            lambda *_a: (_ for _ in ()).throw(AssertionError("unexpected excel ext")),
        )
        mid_out = run_export_job(
            JobContext(
                "",
                "export",
                {
                    "destination_path": "mid.csv",
                    "export_type": "other_tbl",
                    "table_name": "clusters_v0002",
                    "format": "csv",
                },
                st,
                threading.Event(),
            )
        )
        assert "c1,'=u1" in mid_out.read_text(encoding="utf-8")
        assert "\t" not in mid_out.read_text(encoding="utf-8")

        st.get_duckdb_connection().execute("CREATE VIEW big_v AS SELECT 1 AS id FROM range(1048576)")
        with pytest.raises(ValueError, match="EXCEL_ROW_LIMIT_EXCEEDED"):
            run_export_job(
                JobContext(
                    "",
                    "export",
                    {"destination_path": "big_cls.xlsx", "table_name": "big_v", "format": "xlsx"},
                    st,
                    threading.Event(),
                )
            )

        with pytest.raises(ValueError, match="No scored table found"):
            run_export_job(
                JobContext(
                    "",
                    "export",
                    {
                        "destination_path": "bad_mv.parquet",
                        "export_type": "pairs",
                        "model_version": "v9999",
                        "format": "parquet",
                    },
                    st,
                    threading.Event(),
                )
            )
        for bad_fmt in ("json", "xml"):
            with pytest.raises(ValueError, match="Unsupported export format"):
                run_export_job(
                    JobContext(
                        "",
                        "export",
                        {
                            "destination_path": f"bad.{bad_fmt}",
                            "export_type": "clusters",
                            "model_version": "v0002",
                            "format": bad_fmt,
                        },
                        st,
                        threading.Event(),
                    )
                )

        ctx_no_job = JobContext(
            "",
            "export",
            {
                "destination_path": "no_job.parquet",
                "export_type": "pairs",
                "model_version": "v0002",
                "format": "parquet",
            },
            st,
            threading.Event(),
        )
        monkeypatch.setattr(ctx_no_job, "report_progress", lambda *_a: None)
        monkeypatch.setattr(
            st, "get_sqlite_session", lambda: (_ for _ in ()).throw(AssertionError("should not open session"))
        )
        run_export_job(ctx_no_job)


def test_export_mutant_boundaries_cursor_close_and_prevalidated_dest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify store cursor lifecycle, prevalidated_dest nested parent mkdir, exact Excel row cap, and string-seed guard."""
    with ProjectStore(tmp_path / "p_exp_bnd") as st:
        _seed_export_project(st)

        real_cur = st.get_duckdb_cursor()
        spy_cur = MagicMock(wraps=real_cur)
        monkeypatch.setattr(st, "get_duckdb_cursor", lambda: spy_cur)
        nested_outside = tmp_path / "outside_root" / "deep" / "dir" / "pre.csv"
        out = export_to_csv(nested_outside, store=st, table_name="clusters_v0002", prevalidated_dest=True)
        assert out == nested_outside.resolve()
        assert out.is_file()
        spy_cur.close.assert_called_once()

        monkeypatch.setattr(st, "get_active_or_latest_model", lambda *_a: SimpleNamespace(seed="999", version="v0003"))
        lin_str_seed = json.loads(
            write_guild_lineage_json(tmp_path / "str_seed.csv", store=st, model_version="v0003").read_text(
                encoding="utf-8"
            )
        )
        assert (lin_str_seed["active_model_version"], lin_str_seed["seed"]) == ("v0003", 42)

        with duckdb.connect(":memory:") as mem_con:
            mem_con.execute("CREATE TABLE one_row (id INT); INSERT INTO one_row VALUES (1)")
            orig_exec = mem_con.execute

            class _ExactMaxCursor:
                def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
                    if sql.startswith("SELECT COUNT(*)"):
                        return SimpleNamespace(fetchone=lambda: (EXCEL_MAX_DATA_ROWS,))
                    return orig_exec(sql, *args, **kwargs)

            exact_xlsx = export_to_excel(tmp_path / "exact_max.xlsx", con=_ExactMaxCursor(), table_name="one_row")
            assert exact_xlsx.is_file()


@contextmanager
def _flaky_commit_session(orig_sess_cm: Any, lock_state: dict[str, bool]) -> Iterator[Any]:
    from sqlalchemy.exc import OperationalError

    with orig_sess_cm() as sess:
        if not lock_state["tripped"]:
            orig_commit = sess.commit

            def _commit_once() -> None:
                if not lock_state["tripped"]:
                    lock_state["tripped"] = True
                    raise OperationalError("COMMIT", {}, Exception("database is locked"))
                orig_commit()

            sess.commit = _commit_once
        yield sess


def test_export_retry_temp_cleanup_and_parquet_opts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify temp label cleanup, default Parquet ROW_GROUP_SIZE, and @with_db_retry on SQLite lock contention."""
    with ProjectStore(tmp_path / "p_exp_retry") as st:
        _seed_export_project(st)

        dropped_names: list[str | None] = []
        orig_drop = su.drop_rel

        def _spy_drop(cur: Any, name: str | None) -> None:
            dropped_names.append(name)
            orig_drop(cur, name)

        monkeypatch.setattr(su, "drop_rel", _spy_drop)
        open_con = st.get_duckdb_connection()
        lbl_direct = export_to_csv(
            tmp_path / "lbl_direct.csv", con=open_con, store=st, table_name="".join(["lab", "els"])
        )
        assert "1," in lbl_direct.read_text(encoding="utf-8")
        assert len(dropped_names) == 1
        assert dropped_names[0] is not None
        assert len(dropped_names[0].removeprefix("_fuse_export_labels_")) == 8
        assert [
            r[0]
            for r in open_con.execute(
                "SELECT table_name FROM information_schema.tables WHERE starts_with(table_name, '_fuse_export_labels_')"
            ).fetchall()
        ] == []

        spy_pq_con = MagicMock(wraps=open_con)
        export_to_parquet(tmp_path / "default_rgs.parquet", con=spy_pq_con, table_name="clusters_v0002")
        assert any("ROW_GROUP_SIZE 122880" in str(c.args[0]) for c in spy_pq_con.execute.call_args_list if c.args)

        orig_sess_cm = st.get_sqlite_session
        lock_state = {"tripped": False}
        monkeypatch.setattr("fused_engine.storage.database.time.sleep", lambda _s: None)
        monkeypatch.setattr(st, "get_sqlite_session", lambda: _flaky_commit_session(orig_sess_cm, lock_state))
        ctx_retry = JobContext(
            "j_prs",
            "export",
            {
                "destination_path": "retry.parquet",
                "export_type": "pairs",
                "model_version": "v0002",
                "format": "parquet",
            },
            st,
            threading.Event(),
        )
        monkeypatch.setattr(ctx_retry, "report_progress", lambda *_a: None)
        assert run_export_job(ctx_retry).is_file()
        assert lock_state["tripped"] is True


def test_utf16be_preview_and_ingest(tmp_path: Path) -> None:
    """Verify UTF-16BE CSV/TSV preview and full Parquet ingest without temp leaks."""
    u16_csv = tmp_path / "people_be.csv"
    u16_csv.write_bytes(b"\xfe\xff" + "id,name\n1,Alice\n2,Élodie\n".encode("utf-16-be"))
    u16_tsv = tmp_path / "people_be.tsv"
    u16_tsv.write_bytes(b"\xfe\xff" + "id\tname\n10\tBob\n".encode("utf-16-be"))

    with ProjectStore(tmp_path / "p_u16") as st:
        st.initialize_layout("UTF16BE")
        pv_csv = get_source_preview(st, file_path=u16_csv, limit=10)
        assert pv_csv.columns == ["id", "name"]
        assert pv_csv.total_rows == 2
        assert [r["name"] for r in pv_csv.rows] == ["Alice", "Élodie"]

        st.write_config({**st.read_config(), "sources": [{"name": "be_tsv", "file_path": str(u16_tsv)}]})
        pv_ref = get_source_preview(st, "be_tsv", limit=10)
        assert pv_ref.columns == ["id", "name"]
        assert pv_ref.rows[0]["name"] == "Bob"
        assert st.get_table_count("be_tsv") is None

        res = IngestPipeline(st).ingest_source("be_src", u16_csv, unique_id_col="id")
        assert res.row_count == 2
        assert res.columns == ["__row", "id", "name"]
        assert list(st.sources_dir.glob("*.u16be*")) == []


def test_reingest_drops_norm_cache_view_rollback_and_truth_validation(tmp_path: Path) -> None:
    """Verify norm_ cache drop, post-mapping unique_id validation, view rollback on failure, and run_ingest_job truth_col validation."""
    with ProjectStore(tmp_path / "p_stale") as st:
        st.initialize_layout("Stale Norm")
        c1 = tmp_path / "s1.csv"
        c2 = tmp_path / "s2.csv"
        c1.write_text("raw_id,name,cluster\n1,Alice,c1\n", encoding="utf-8")
        c2.write_text("raw_id,name,cluster\n1,Alice,c1\n2,Bob,c2\n", encoding="utf-8")

        pipe = IngestPipeline(st)
        pipe.ingest_source("s", c1, unique_id_col="raw_id")
        con = st.get_duckdb_connection()
        con.execute('CREATE TABLE "norm_s" AS SELECT * FROM "src_s"')
        norm_pq = st.cache_dir / "norm_s.parquet"
        norm_pq.write_bytes(b"stale")

        pipe.ingest_source("s", c2, unique_id_col="raw_id")
        assert not norm_pq.exists()
        assert con.execute("SELECT 1 FROM information_schema.tables WHERE table_name='norm_s'").fetchone() is None

        c3 = tmp_path / "s3.csv"
        c3.write_text("raw_id,name,cluster\n9,Eve,c9\n", encoding="utf-8")
        with (
            patch.object(pipe, "_catalog_source", side_effect=RuntimeError("cat_fail")),
            pytest.raises(RuntimeError, match="cat_fail"),
        ):
            pipe.ingest_source("s", c3, unique_id_col="raw_id")
        assert con.execute('SELECT COUNT(*) FROM "src_s"').fetchone() == (2,)

        with (
            patch.object(pipe, "_catalog_source", side_effect=RuntimeError("init_fail")),
            pytest.raises(RuntimeError, match="init_fail"),
        ):
            pipe.ingest_source("new_src", c3, unique_id_col="raw_id")
        assert not (st.sources_dir / "new_src.parquet").exists()
        assert con.execute("SELECT 1 FROM information_schema.tables WHERE table_name='src_new_src'").fetchone() is None

        st.write_config(
            {
                **st.read_config(),
                "sources": [{"name": "s", "unique_id_col": "raw_id", "mapping": {"raw_id": "unique_id"}}],
            }
        )
        register_source_view(st, "s", st.sources_dir / "s.parquet", unique_id_col="unique_id")
        with pytest.raises(ValueError, match="raw_id"):
            register_source_view(st, "s", st.sources_dir / "s.parquet", unique_id_col="raw_id")
        re_mapped = pipe.ingest_source("s", c2, unique_id_col="raw_id")
        assert re_mapped.unique_id_col == "unique_id"
        assert "unique_id" in re_mapped.columns

        c4 = tmp_path / "s4_extra.csv"
        c4.write_text("raw_id,name,cluster,extra_col\n9,Eve,c9,ex\n", encoding="utf-8")
        with (
            patch.object(pipe, "_catalog_source", side_effect=RuntimeError("schema_fail")),
            pytest.raises(RuntimeError, match="schema_fail"),
        ):
            pipe.ingest_source("s", c4, unique_id_col="raw_id")
        assert "extra_col" not in [r[0] for r in con.execute('DESCRIBE "src_s"').fetchall()]

        st.write_config(
            {
                **st.read_config(),
                "sources": [{"name": "t_map", "mapping": {"raw_id": "unique_id", "cluster": "truth_cluster"}}],
            }
        )
        with st.get_sqlite_session() as sess:
            sess.add_all(
                [
                    Job(id="j_bad_truth", kind="import", status="running"),
                    Job(id="j_none_truth", kind="import", status="running"),
                    Job(id="j_map_truth", kind="import", status="running"),
                ]
            )
            sess.commit()
        with patch("fused_engine.ingest.submit_profile_job"):
            with pytest.raises(ValueError, match="truth_col"):
                run_ingest_job(
                    JobContext(
                        "j_bad_truth",
                        "import",
                        {"name": "t_bad", "file_path": str(c1), "unique_id_col": "raw_id", "truth_col": "missing_col"},
                        st,
                        threading.Event(),
                    )
                )
            assert not (st.sources_dir / "t_bad.parquet").exists()
            run_ingest_job(
                JobContext(
                    "j_none_truth",
                    "import",
                    {"name": "t_none", "file_path": str(c1), "unique_id_col": "raw_id", "truth_col": "__none__"},
                    st,
                    threading.Event(),
                )
            )
            run_ingest_job(
                JobContext(
                    "j_map_truth",
                    "import",
                    {"name": "t_map", "file_path": str(c1), "unique_id_col": "raw_id", "truth_col": "cluster"},
                    st,
                    threading.Event(),
                )
            )
        srcs = {s["name"]: s for s in st.read_config()["sources"]}
        assert srcs["t_none"]["truth_col"] == "__none__"
        assert srcs["t_map"]["truth_col"] == "truth_cluster"


def _seed_cached_source(
    st: ProjectStore, tmp_path: Path
) -> tuple[IngestPipeline, duckdb.DuckDBPyConnection, Path, Path, Path]:
    st.initialize_layout("Preserve Caches")
    c1 = tmp_path / "s1.csv"
    c2 = tmp_path / "s2.csv"
    c1.write_text("raw_id,name\n1,Alice\n", encoding="utf-8")
    c2.write_text("raw_id,name\n1,Alice\n2,Bob\n", encoding="utf-8")
    pipe = IngestPipeline(st)
    pipe.ingest_source("t_none", c1, unique_id_col="raw_id", truth_col="__none__")
    con = st.get_duckdb_connection()
    ensure_profile_table(con, "t_none")
    save_column_profile(
        con,
        "t_none",
        ColumnProfile(
            "name", "VARCHAR", 1, 0, 0.0, 1, "Alice", "Alice", 5.0, [], [], JunkStats(), None, None, datetime.now(UTC)
        ),
    )
    prof_pq = st.cache_dir / "profile_t_none.parquet"
    prof_pq.write_bytes(b"prof")
    con.execute('CREATE TABLE "norm_t_none" AS SELECT * FROM "src_t_none"')
    norm_t_pq = st.cache_dir / "norm_t_none.parquet"
    norm_t_pq.write_bytes(b"norm")
    st.mark_stage_done("normalize")
    return pipe, con, c2, prof_pq, norm_t_pq


def test_reingest_pre_errors_preserve_profile_and_norm_caches(tmp_path: Path) -> None:
    """Verify early re-ingest validation/corruption/pre-cancel errors preserve existing profile and norm caches."""
    with ProjectStore(tmp_path / "p_pre_err") as st:
        pipe, con, c2, prof_pq, norm_t_pq = _seed_cached_source(st, tmp_path)
        bad_csv = tmp_path / "corrupt_empty.csv"
        bad_csv.write_bytes(b"")
        pre_cancel = threading.Event()
        pre_cancel.set()
        with st.get_sqlite_session() as sess:
            sess.add(Job(id="j_pre_can", kind="import", status="running"))
            sess.commit()

        bad_calls: tuple[Callable[[], object], ...] = (
            lambda: pipe.ingest_source("t_none", bad_csv, unique_id_col="raw_id"),
            lambda: pipe.ingest_source(
                "t_none", c2, unique_id_col="raw_id", job_ctx=JobContext("j_pre_can", "import", {}, st, pre_cancel)
            ),
            lambda: pipe.ingest_source("t_none", c2, unique_id_col="missing_uid"),
            lambda: pipe.ingest_source("t_none", c2, unique_id_col="raw_id", truth_col="missing_truth"),
        )
        for fn in bad_calls:
            with pytest.raises((CorruptedFileError, EmptyFileError, JobCancelledException, ValueError)):
                fn()

        assert con.execute('SELECT COUNT(*) FROM "src_t_none"').fetchone() == (1,)
        assert get_column_profile_cache(con, "t_none", "name") is not None
        assert prof_pq.is_file()
        assert norm_t_pq.is_file()
        assert st.get_stage_state()["normalize"]["status"] == "done"


def test_reingest_midflight_cancels_preserve_profile_and_norm_caches(tmp_path: Path) -> None:
    """Verify mid-flight replace/view cancellations and config write failures roll back cleanly before succeeding."""
    with ProjectStore(tmp_path / "p_preserve") as st:
        pipe, con, c2, prof_pq, norm_t_pq = _seed_cached_source(st, tmp_path)
        with st.get_sqlite_session() as sess:
            sess.add_all(
                [
                    Job(id="j_post_rep", kind="import", status="running"),
                    Job(id="j_post_syn", kind="import", status="running"),
                ]
            )
            sess.commit()

        post_ev = threading.Event()
        orig_replace = su.replace_atomic

        def _cancel_after_replace(src: Path, dst: Path) -> None:
            orig_replace(src, dst)
            if dst.name == "t_none.parquet" and not post_ev.is_set():
                post_ev.set()

        with (
            patch("fused_engine.sqlutil.replace_atomic", side_effect=_cancel_after_replace),
            pytest.raises(JobCancelledException),
        ):
            pipe.ingest_source(
                "t_none", c2, unique_id_col="raw_id", job_ctx=JobContext("j_post_rep", "import", {}, st, post_ev)
            )

        syn_ev = threading.Event()
        orig_reg_view = register_source_view

        def _cancel_after_view(
            store: ProjectStore,
            source_name: str,
            parquet_path: Path | str,
            unique_id_col: str | None = None,
            *,
            con: duckdb.DuckDBPyConnection | None = None,
            invalidate_caches: bool = True,
        ) -> str:
            res = orig_reg_view(
                store, source_name, parquet_path, unique_id_col, con=con, invalidate_caches=invalidate_caches
            )
            if source_name == "t_none" and not syn_ev.is_set():
                syn_ev.set()
            return res

        with (
            patch("fused_engine.ingest.register_source_view", side_effect=_cancel_after_view),
            pytest.raises(JobCancelledException),
        ):
            pipe.ingest_source(
                "t_none", c2, unique_id_col="raw_id", job_ctx=JobContext("j_post_syn", "import", {}, st, syn_ev)
            )
        with (
            patch.object(st, "write_config", side_effect=OSError("cfg_write_fail")),
            pytest.raises(OSError, match="cfg_write_fail"),
        ):
            pipe.ingest_source("t_none", c2, unique_id_col="raw_id")

        assert con.execute('SELECT COUNT(*) FROM "src_t_none"').fetchone() == (1,)
        assert get_column_profile_cache(con, "t_none", "name") is not None
        assert prof_pq.is_file()
        assert norm_t_pq.is_file()
        assert st.get_stage_state()["normalize"]["status"] == "done"

        pipe.ingest_source("t_none", c2, unique_id_col="raw_id")
        assert con.execute('SELECT COUNT(*) FROM "src_t_none"').fetchone() == (2,)
        assert get_column_profile_cache(con, "t_none", "name") is None
        assert not prof_pq.exists()
        assert not norm_t_pq.exists()


def test_presets_transactions_lr_and_fake1000_dob_sentinel() -> None:
    """Verify transactions_origin_destination l/r date offset rules + Same day level, and fake_1000 dob sentinel."""
    tx_cfg = _PRESET_CONFIGS["transactions_origin_destination"]
    tx_rules = {b["id"]: b["rule_sql"] for b in tx_cfg["blocking"]}
    assert '(r."transaction_date" + INTERVAL 1 DAY) = l."transaction_date"' in tx_rules["br_memo4_plus1d"]
    assert '(r."transaction_date" + INTERVAL 2 DAY) = l."transaction_date"' in tx_rules["br_memo4_plus2d"]
    tx_date_cmp = next(c for c in tx_cfg["comparisons"] if c["output_column_name"] == "transaction_date")
    tx_lvls = tx_date_cmp["comparison_levels"]
    assert tx_lvls[0]["is_null_level"] is True
    assert tx_lvls[1]["sql_condition"] == '"transaction_date_l" = "transaction_date_r"'
    assert tx_lvls[1]["label"] == "Same day"

    f1k_cfg = _PRESET_CONFIGS["fake_1000"]
    dob_cmp = next(c for c in f1k_cfg["comparisons"] if c["output_column_name"] == "dob")
    dob_null = dob_cmp["comparison_levels"][0]
    assert dob_null["is_null_level"] is True
    assert 'damerau_levenshtein(CAST("dob_l" AS VARCHAR), CAST("dob_r" AS VARCHAR)) = -100' in dob_null["sql_condition"]


def test_catalog_source_syncs_top_level_unique_id_and_handles_null_sources(tmp_path: Path) -> None:
    """Verify _catalog_source syncs unique_id_column_name and treats null sources config as empty."""
    with ProjectStore(tmp_path / "p_uid_sync") as st:
        st.initialize_layout("UID Sync")
        pipe = IngestPipeline(st)
        c_a = tmp_path / "a.csv"
        c_b = tmp_path / "b.csv"
        c_a2 = tmp_path / "a2.csv"
        c_a.write_text("id_a,name\n1,Alice\n", encoding="utf-8")
        c_b.write_text("id_b,name\n2,Bob\n", encoding="utf-8")
        c_a2.write_text("id_b,name\n3,Carol\n", encoding="utf-8")

        pipe.ingest_source("a", c_a, unique_id_col="id_a")
        assert st.read_config().get("unique_id_column_name") == "id_a"
        pipe.ingest_source("b", c_b, unique_id_col="id_b")
        assert "unique_id_column_name" not in st.read_config()
        pipe.ingest_source("a", c_a2, unique_id_col="id_b")
        assert st.read_config().get("unique_id_column_name") == "id_b"

    with ProjectStore(tmp_path / "p_null_src") as st_null:
        st_null.initialize_layout("Null Sources")
        st_null.write_config({**st_null.read_config(), "sources": None})
        csv_path = tmp_path / "only.csv"
        csv_path.write_text("id,name\n1,Alice\n", encoding="utf-8")
        IngestPipeline(st_null).ingest_source("a", csv_path, unique_id_col="id")
        assert [s["name"] for s in st_null.read_config()["sources"]] == ["a"]


def test_reingest_cancel_then_resume_and_preview_encoding_override(tmp_path: Path) -> None:
    """Verify re-ingest cancel-then-resume does not reuse restored backup, and preview passes encoding override."""
    with ProjectStore(tmp_path / "p_res_enc") as st:
        st.initialize_layout("Resume And Preview Encoding")
        pipe = IngestPipeline(st)
        r1 = tmp_path / "r1.csv"
        r2 = tmp_path / "r2.csv"
        r1.write_text("id,val\n1,old1\n2,old2\n", encoding="utf-8")
        r2.write_text("id,val\n10,new1\n20,new2\n", encoding="utf-8")
        pipe.ingest_source("r_src", r1, unique_id_col="id")

        with st.get_sqlite_session() as s:
            s.add(Job(id="j_re_res", kind="import", status="running"))
            s.commit()

        cancel_ev = threading.Event()
        ctx = JobContext(
            "j_re_res", "import", {"name": "r_src", "file_path": str(r2), "unique_id_col": "id"}, st, cancel_ev
        )
        orig_reg = register_source_view

        def _cancel_on_view(
            store: ProjectStore,
            source_name: str,
            parquet_path: Path | str,
            unique_id_col: str | None = None,
            *,
            con: duckdb.DuckDBPyConnection | None = None,
            invalidate_caches: bool = True,
        ) -> str:
            res = orig_reg(
                store, source_name, parquet_path, unique_id_col, con=con, invalidate_caches=invalidate_caches
            )
            cancel_ev.set()
            return res

        with (
            patch("fused_engine.ingest.register_source_view", side_effect=_cancel_on_view),
            pytest.raises(JobCancelledException),
        ):
            pipe.ingest_source("r_src", r2, unique_id_col="id", job_ctx=ctx)

        con = st.get_duckdb_connection()
        assert con.execute('SELECT val FROM "src_r_src" ORDER BY id').fetchall() == [("old1",), ("old2",)]
        assert ctx.is_checkpoint_done("convert", "r_src") is True

        cancel_ev.clear()
        resumed = pipe.ingest_source("r_src", r2, unique_id_col="id", job_ctx=ctx)
        assert resumed.row_count == 2
        assert con.execute('SELECT id, val FROM "src_r_src" ORDER BY id').fetchall() == [(10, "new1"), (20, "new2")]

        late_latin = tmp_path / "late_latin.csv"
        pad_rows = "".join(f"{i},ascii\n" for i in range(8000))
        late_latin.write_bytes(b"id,name\n" + pad_rows.encode("ascii") + b"9999,Ren\xe9\n")
        assert sniff_csv_charset(late_latin) == "utf-8"
        pv = get_source_preview(st, file_path=late_latin, limit=5, encoding="latin-1")
        assert pv.columns == ["id", "name"]
        assert pv.total_rows == 8001


def _write_mixed_and_hidden_xlsx(path: Path) -> None:
    cells = [
        f'<row r="{r}"><c r="A{r}"><v>{r - 1}</v></c><c r="B{r}"><v>{10000 + r}</v></c><c r="C{r}"><v>{r - 1}.5</v></c></row>'
        for r in range(2, 2055)
    ]
    cells.append(
        '<row r="2055"><c r="A2055"><v>2054</v></c><c r="B2055" t="inlineStr"><is><t>ABC-99</t></is></c><c r="C2055"><v>2054.5</v></c></row>'
    )
    vis_xml = (
        '<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
        '<row r="1"><c r="A1" t="inlineStr"><is><t>id</t></is></c><c r="B1" t="inlineStr"><is><t>zip</t></is></c><c r="C1" t="inlineStr"><is><t>amt</t></is></c></row>'
        + "".join(cells)
        + "</sheetData></worksheet>"
    )
    hid_xml = '<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>wrong</t></is></c></row></sheetData></worksheet>'
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            '<Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>',
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        )
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
            '<sheet name="HiddenCover" sheetId="1" state="hidden" r:id="rId1"/>'
            '<sheet name="VisibleData" sheetId="2" r:id="rId2"/></sheets></workbook>',
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/></Relationships>',
        )
        zf.writestr("xl/worksheets/sheet1.xml", hid_xml)
        zf.writestr("xl/worksheets/sheet2.xml", vis_xml)


def test_post64k_cp1252_csv_xlsx_mixed_bigint_ids_and_raw_catalog_cols(tmp_path: Path) -> None:
    """Verify post-64KB CP1252 CSV retry, XLSX mixed-type + integral DOUBLE->BIGINT IDs + visible sheet preview, and raw catalog columns."""
    late_cp1252 = tmp_path / "late_cp1252.csv"
    late_cp1252.write_bytes(
        b"id,name\n"
        + "".join(f"{i},John Smith\n" for i in range(1, 6001)).encode("ascii")
        + "6001,René Descartes — €100\n".encode("cp1252")
    )
    bom_corrupt = tmp_path / "bom_corrupt.csv"
    bom_corrupt.write_bytes(
        b"\xef\xbb\xbfid,name\n"
        + "".join(f"{i},John Smith\n" for i in range(1, 6001)).encode("ascii")
        + b"6001,\xff\xfe\n"
    )

    int_xlsx = tmp_path / "int_ids.xlsx"
    con0 = duckdb.connect(":memory:")
    try:
        ensure_excel_extension(con0)
        con0.execute(
            f"COPY (SELECT 1 AS id, 'Alice' AS given_name, 19.99 AS price UNION ALL SELECT 2, 'Bob', 20.0) TO '{int_xlsx.as_posix()}' (FORMAT xlsx, HEADER true)"
        )
    finally:
        con0.close()

    mixed_xlsx = tmp_path / "mixed_hidden.xlsx"
    _write_mixed_and_hidden_xlsx(mixed_xlsx)

    with ProjectStore(tmp_path / "p_edge_ingest") as st:
        st.initialize_layout("Edge Ingest")
        pipe = IngestPipeline(st)

        res_cp = pipe.ingest_source("cp_late", late_cp1252, unique_id_col="id")
        assert res_cp.row_count == 6001
        con = st.get_duckdb_connection()
        assert con.execute("SELECT name FROM src_cp_late WHERE id = 6001").fetchone() == ("René Descartes — €100",)
        assert get_source_preview(st, file_path=late_cp1252, limit=5).total_rows > 0

        with pytest.raises(CorruptedFileError):
            pipe.ingest_source("bom_bad", bom_corrupt, unique_id_col="id")

        res_int = pipe.ingest_source("xlsx_int", int_xlsx, unique_id_col="id")
        assert res_int.row_count == 2
        assert res_int.schema["id"] == "BIGINT"
        assert res_int.schema["price"] == "DOUBLE"
        assert [r[0] for r in con.execute("SELECT CAST(id AS VARCHAR) FROM src_xlsx_int ORDER BY id").fetchall()] == [
            "1",
            "2",
        ]

        res_mix = pipe.ingest_source("xlsx_mix", mixed_xlsx, unique_id_col="id")
        assert res_mix.row_count == 2054
        assert con.execute(
            "SELECT CAST(id AS VARCHAR), zip FROM src_xlsx_mix WHERE CAST(id AS VARCHAR) = '2054'"
        ).fetchone() == ("2054", "ABC-99")

        st.write_config(
            {
                **st.read_config(),
                "sources": [*st.read_config()["sources"], {"name": "unmounted_mix", "file_path": str(mixed_xlsx)}],
            }
        )
        ref_sql = _resolve_preview_ref(st, con, "unmounted_mix")
        assert ref_sql is not None
        assert "VisibleData" in ref_sql

        st.write_config(
            {
                **st.read_config(),
                "sources": [
                    {"name": "sec", "columns": ["id", "given_name", "price"], "mapping": {"given_name": "fname"}}
                ],
            }
        )
        pipe.ingest_source("sec", int_xlsx, unique_id_col="id")
        sec_cfg = next(s for s in st.read_config()["sources"] if s["name"] == "sec")
        assert sec_cfg["columns"] == ["id", "given_name", "price"]
        assert sec_cfg["mapping"] == {"given_name": "fname"}
        assert "fname" in [r[0] for r in con.execute("DESCRIBE src_sec").fetchall()]


def test_transcode_utf16be_max_bytes_and_register_view_limit_zero(tmp_path: Path) -> None:
    """Verify _transcode_utf16be_to_utf8 max_bytes truncation, ensure_excel_extension fallback, and register_source_view LIMIT 0 validation."""
    src_u16 = tmp_path / "be_trunc.csv"
    dst_u8 = tmp_path / "be_trunc.utf8.csv"
    src_u16.write_bytes(b"\xfe\xff" + "id,name\n1,Alice\n2,Bob\n3,Carol\n".encode("utf-16-be"))
    ext_dir = tmp_path / "ext_bundle"
    ext_dir.mkdir()
    bundled_ext = ext_dir / "fake_ext.duckdb_extension"
    bundled_bytes = b"not-a-valid-extension"
    bundled_ext.write_bytes(bundled_bytes)
    from fused_engine.storage import duckdb_runtime as duckdb_rt

    fake_pin = {
        (duckdb.__version__, duckdb_rt.duckdb_platform_dir(), "fake_ext.duckdb_extension"): hashlib.sha256(
            bundled_bytes
        ).hexdigest()
    }
    mock_con = MagicMock()
    mock_con.execute.side_effect = [duckdb.IOException("not installed"), None]

    _transcode_utf16be_to_utf8(src_u16, dst_u8, max_bytes=40)
    with (
        patch("fused_engine.ingest._find_bundled_extension_dir", return_value=ext_dir),
        patch.dict(duckdb_rt.BUNDLED_EXTENSION_SHA256, fake_pin),
    ):
        ensure_excel_extension(mock_con, "fake_ext")

    assert dst_u8.read_text(encoding="utf-8") == "id,name\n1,Alice\n"
    assert mock_con.execute.call_count == 2
    assert bundled_ext.resolve().as_posix() in mock_con.execute.call_args_list[1].args[0]

    with duckdb.connect(":memory:") as real_con:
        with (
            patch("fused_engine.ingest._find_bundled_extension_dir", return_value=None),
            pytest.raises(CorruptedFileError, match="not found"),
        ):
            ensure_excel_extension(real_con, "fake_ext")
        with (
            patch("fused_engine.ingest._find_bundled_extension_dir", return_value=ext_dir),
            patch.dict(duckdb_rt.BUNDLED_EXTENSION_SHA256, fake_pin),
            pytest.raises(CorruptedFileError, match="extension load failed"),
        ):
            ensure_excel_extension(real_con, "fake_ext")

    pq_path = tmp_path / "src.parquet"
    pq.write_table(pa.table({"id": [1, 2, 3], "name": ["a", "b", "c"]}), str(pq_path))
    with ProjectStore(tmp_path / "p_reg") as st:
        st.initialize_layout("RegLimitZero")
        spy_con = MagicMock(wraps=st.get_duckdb_connection())
        view_name = register_source_view(st, "s_fast", pq_path, unique_id_col="id", con=spy_con)
        assert view_name == "src_s_fast"
        executed_sql = [str(c.args[0]) for c in spy_con.execute.call_args_list]
        assert f'SELECT 1 FROM "{view_name}" LIMIT 0' in executed_sql
        assert not any("count(" in sql.lower() for sql in executed_sql)


def _make_xlsx_with_workbook_xml(path: Path, workbook_xml: bytes, *, compress: int = zipfile.ZIP_DEFLATED) -> None:
    with zipfile.ZipFile(path, "w", compression=compress) as zf:
        zf.writestr("xl/workbook.xml", workbook_xml)


def test_get_xlsx_sheets_rejects_dtd_billion_laughs_and_spoofed_oversized_zip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify get_xlsx_sheets parses visible sheets via expat, rejects DTD/entity expansion, and bounds decompressed reads even on spoofed zip headers."""
    import fused_engine.ingest as ingest_mod

    valid_ns = tmp_path / "valid_ns.xlsx"
    _make_xlsx_with_workbook_xml(
        valid_ns,
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheets>'
        b'<sheet name="Hidden" sheetId="1" state="hidden"/>'
        b'<sheet name="VeryHidden" sheetId="2" state="veryHidden"/>'
        b'<sheet name="VisibleA" sheetId="3"/>'
        b"</sheets></workbook>",
    )
    assert get_xlsx_sheets(valid_ns) == ["VisibleA"]

    valid_plain = tmp_path / "valid_plain.xlsx"
    _make_xlsx_with_workbook_xml(
        valid_plain, b'<workbook><sheets><sheet name="PlainSheet" sheetId="1"/></sheets></workbook>'
    )
    assert get_xlsx_sheets(valid_plain) == ["PlainSheet"]

    billion_laughs = tmp_path / "billion_laughs.xlsx"
    _make_xlsx_with_workbook_xml(
        billion_laughs,
        b'<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;&lol;&lol;">]><workbook><sheets><sheet name="&lol2;"/></sheets></workbook>',
    )
    with pytest.raises(CorruptedFileError, match="forbidden DTD or entity"):
        get_xlsx_sheets(billion_laughs)

    xxe_dtd = tmp_path / "xxe_dtd.xlsx"
    _make_xlsx_with_workbook_xml(
        xxe_dtd,
        b'<?xml version="1.0"?><!DOCTYPE foo SYSTEM "http://127.0.0.1/evil.dtd"><workbook><sheets><sheet name="S1"/></sheets></workbook>',
    )
    with pytest.raises(CorruptedFileError, match="forbidden DTD or entity"):
        get_xlsx_sheets(xxe_dtd)

    spoofed = tmp_path / "spoofed_size.xlsx"
    oversized_body = b'<workbook><sheets><sheet name="S1"/></sheets><!--' + (b"A" * 2048) + b"--></workbook>"
    _make_xlsx_with_workbook_xml(spoofed, oversized_body)
    orig_getinfo = zipfile.ZipFile.getinfo
    header_check_seen = False

    def _spoofed_getinfo(self: zipfile.ZipFile, name: str) -> zipfile.ZipInfo:
        nonlocal header_check_seen
        info = orig_getinfo(self, name)
        if name == "xl/workbook.xml" and not header_check_seen:
            header_check_seen = True
            fake = zipfile.ZipInfo(info.filename)
            fake.file_size = 16
            return fake
        return info

    monkeypatch.setattr(ingest_mod, "_MAX_WORKBOOK_XML_BYTES", 512)
    monkeypatch.setattr(zipfile.ZipFile, "getinfo", _spoofed_getinfo)
    with pytest.raises(CorruptedFileError, match="exceeds 16 MiB limit"):
        get_xlsx_sheets(spoofed)


def test_source_view_file_row_number_predicate_pushdown_and_fallback(tmp_path: Path) -> None:
    """Verify src_<name> uses file_row_number + 1 AS __row for Parquet predicate pushdown without column leak, falling back when raw Parquet has file_row_number."""
    with ProjectStore(tmp_path / "p_frn") as st:
        st.initialize_layout("FRN Test")
        con = st.get_duckdb_connection()

        normal_pq = st.sources_dir / "people.parquet"
        pq.write_table(pa.table({"id": list(range(100, 110)), "name": [f"n{i}" for i in range(10)]}), normal_pq)
        register_source_view(st, "people", normal_pq, unique_id_col="id", con=con)

        desc = [(str(r[0]), str(r[1])) for r in con.execute('DESCRIBE "src_people"').fetchall()]
        assert desc == [("__row", "BIGINT"), ("id", "BIGINT"), ("name", "VARCHAR")]
        assert "file_row_number" not in [c for c, _ in desc]
        assert con.execute('SELECT __row, id FROM "src_people" ORDER BY __row').fetchall() == [
            (i + 1, 100 + i) for i in range(10)
        ]
        assert con.execute('SELECT __row, name FROM "src_people" WHERE id = 105').fetchall() == [(6, "n5")]

        plan = str(con.execute('EXPLAIN SELECT * FROM "src_people" WHERE id = 105').fetchall()[0][1])
        assert "READ_PARQUET" in plan
        assert "WINDOW" not in plan
        assert "id=105" in plan

        colliding_pq = st.sources_dir / "legacy.parquet"
        pq.write_table(pa.table({"file_row_number": [90, 91, 92], "label": ["a", "b", "c"]}), colliding_pq)
        register_source_view(st, "legacy", colliding_pq, con=con)

        legacy_desc = [(str(r[0]), str(r[1])) for r in con.execute('DESCRIBE "src_legacy"').fetchall()]
        assert legacy_desc == [("__row", "BIGINT"), ("file_row_number", "BIGINT"), ("label", "VARCHAR")]
        assert con.execute('SELECT __row, file_row_number, label FROM "src_legacy" ORDER BY __row').fetchall() == [
            (1, 90, "a"),
            (2, 91, "b"),
            (3, 92, "c"),
        ]

        upper_pq = st.sources_dir / "legacy_up.parquet"
        pq.write_table(pa.table({"FILE_ROW_NUMBER": [7, 8], "label": ["x", "y"]}), upper_pq)
        register_source_view(st, "legacy_up", upper_pq, con=con)
        assert con.execute('SELECT __row, "FILE_ROW_NUMBER" FROM "src_legacy_up" ORDER BY __row').fetchall() == [
            (1, 7),
            (2, 8),
        ]


_CP1252_HIGH_CHARS = bytes(b for b in range(0x80, 0x100) if b not in {0x81, 0x8D, 0x8F, 0x90, 0x9D}).decode("cp1252")
_SAFE_COL_STRAT = st.from_regex(r"[a-z][a-z0-9_]{1,8}", fullmatch=True).filter(
    lambda s: s not in {"id", "__row", "file_row_number"}
)
_UNICODE_CELL_STRAT = st.text(
    alphabet=st.characters(blacklist_categories=("Cc", "Cs"), blacklist_characters='\r\n\0\ufeff,"'),
    min_size=1,
    max_size=24,
).map(lambda s: f"v_{s}")
_CP1252_CELL_STRAT = st.text(
    alphabet=st.sampled_from(
        list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-" + _CP1252_HIGH_CHARS)
    ),
    min_size=1,
    max_size=24,
).map(lambda s: f"\u20ac_{s}")
_OWASP_PREFIX_STRAT = st.sampled_from(["=", "+", "-", "@", "\t", "\n", "\r"])
_EXPORT_BODY_STRAT = st.text(
    alphabet=st.characters(blacklist_categories=("Cc", "Cs"), blacklist_characters="\0"), max_size=20
)
_BENIGN_EXPORT_STRAT = st.text(
    alphabet=st.characters(blacklist_categories=("Cc", "Cs"), blacklist_characters="\0"), min_size=1, max_size=20
).filter(
    lambda s: (
        s[0] not in ("=", "+", "-", "@", "\t", "\n", "\r")
        and (not s.lstrip() or s.lstrip()[0] not in ("=", "+", "-", "@"))
    )
)


def _encode_csv_payload(csv_text: str, mode: str) -> bytes:
    if mode == "utf-8":
        return csv_text.encode("utf-8")
    if mode == "utf-8-sig":
        return csv_text.encode("utf-8-sig")
    if mode == "utf-16-le":
        return b"\xff\xfe" + csv_text.encode("utf-16-le")
    if mode == "utf-16-be":
        return b"\xfe\xff" + csv_text.encode("utf-16-be")
    return csv_text.encode("cp1252")


@given(
    mode=st.sampled_from(["utf-8", "utf-8-sig", "utf-16-le", "utf-16-be", "cp1252"]),
    col_name=_SAFE_COL_STRAT,
    data=st.data(),
)
@settings(deadline=None)
def test_prop_ingest_charset_bom_lossless_roundtrip(mode: str, col_name: str, data: st.DataObject) -> None:
    """Property: UTF-8, UTF-8-SIG, UTF-16-LE/BE BOM, and cp1252 high-byte CSVs ingest losslessly without mojibake or residual BOM."""
    cell_strat = _CP1252_CELL_STRAT if mode == "cp1252" else _UNICODE_CELL_STRAT
    values = data.draw(st.lists(cell_strat, min_size=1, max_size=6))
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["id", col_name])
    for idx, val in enumerate(values, start=1):
        writer.writerow([str(idx), val])
    payload = _encode_csv_payload(buf.getvalue(), mode)

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        csv_path = tmp_dir / "prop_in.csv"
        csv_path.write_bytes(payload)
        sniffed = sniff_csv_charset(csv_path)
        expected_sniffs = {
            "utf-8": ("utf-8",),
            "utf-8-sig": ("utf-8-sig",),
            "utf-16-le": ("utf-16le",),
            "utf-16-be": ("utf-16be",),
            "cp1252": ("cp1252", "utf-8"),
        }[mode]
        if mode != "cp1252":
            assert sniffed in expected_sniffs

        with ProjectStore(tmp_dir / "proj") as store:
            store.initialize_layout("PropIngest")
            res = IngestPipeline(store).ingest_source("prop_src", csv_path, unique_id_col="id")
            assert all("\ufeff" not in col for col in res.columns)
            assert res.columns == ["__row", "id", col_name]
            rows = (
                store.get_duckdb_connection()
                .execute(f'SELECT id, {su.escape_identifier(col_name)} FROM "src_prop_src" ORDER BY id')
                .fetchall()
            )
            assert rows == [(idx, val) for idx, val in enumerate(values, start=1)]
            assert all(isinstance(r[1], str) and "\ufeff" not in r[1] for r in rows)


@given(prefix=_OWASP_PREFIX_STRAT, danger_body=_EXPORT_BODY_STRAT, benign=_BENIGN_EXPORT_STRAT)
@settings(deadline=None)
def test_prop_export_owasp_formula_sanitization(prefix: str, danger_body: str, benign: str) -> None:
    """Property: export.py prefixes (=, +, -, @, \\t, \\n, \\r) with a single quote when enabled and leaves benign strings untouched."""
    dangerous = f"{prefix}{danger_body}"
    with tempfile.TemporaryDirectory() as td, duckdb.connect(":memory:") as con:
        con.execute("CREATE TABLE prop_exp (id INT, val VARCHAR)")
        con.executemany("INSERT INTO prop_exp VALUES (?, ?)", [(1, dangerous), (2, benign)])
        san_path = Path(td) / "sanitized.csv"
        raw_path = Path(td) / "unsanitized.csv"

        export_to_csv(san_path, con=con, table_name="prop_exp", sanitize_formulas=True)
        export_to_csv(raw_path, con=con, table_name="prop_exp", sanitize_formulas=False)

        with san_path.open("r", encoding="utf-8", newline="") as f:
            san_rows = list(csv.reader(f))
        with raw_path.open("r", encoding="utf-8", newline="") as f:
            raw_rows = list(csv.reader(f))

        assert san_rows[0] == ["id", "val"]
        assert san_rows[1][1] == f"'{dangerous}"
        assert san_rows[1][1][0] not in ("=", "+", "-", "@", "\t", "\n", "\r")
        assert san_rows[2][1] == benign
        assert raw_rows[1][1] == dangerous
        assert raw_rows[2][1] == benign


def test_sniff_csv_charset_boundaries_and_build_source_view_sql_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify truncated UTF-8, multibyte cp932, 63-vs-64 byte cp1251 boundary, no-NUL utf_16 guard, and view SQL guards."""
    trunc_u8 = tmp_path / "trunc_u8.csv"
    trunc_u8.write_bytes(b"a\xc3")
    assert sniff_csv_charset(trunc_u8) == "utf-8"

    sjis_csv = tmp_path / "sjis.csv"
    sjis_csv.write_bytes("id,name\n1,東京特許許可局\n2,東京都渋谷区\n".encode("shift_jis"))
    assert sniff_csv_charset(sjis_csv) == "cp932"

    cp1251_full = "id,name\n1,Привет мир Москва Россия Санкт Петербург Новосибирск Екатеринбург\n".encode("cp1251")
    cp1251_63 = tmp_path / "cp1251_63.csv"
    cp1251_64 = tmp_path / "cp1251_64.csv"
    cp1251_63.write_bytes(cp1251_full[:63])
    cp1251_64.write_bytes(cp1251_full[:64])
    assert sniff_csv_charset(cp1251_63) == "cp1252"
    assert sniff_csv_charset(cp1251_64) == "cp1251"
    euro_cp1252 = tmp_path / "euro_cp1252.csv"
    euro_cp1252.write_bytes(
        "id,val_col\n1,\u20ac_0\n2,\u20ac_0\n3,\u20ac_0\n4,\u20ac_000\n5,\u20ac_00000000\n6,\u20ac_000000000000\n".encode(
            "cp1252"
        )
    )
    assert sniff_csv_charset(euro_cp1252) == "cp1252"

    no_nul_non_utf8 = tmp_path / "no_nul_u16_guess.csv"
    no_nul_non_utf8.write_bytes(b"col\n\x80abc")
    fake_matches = MagicMock()
    fake_matches.best.return_value = SimpleNamespace(encoding="utf_16")
    fake_matches.__iter__.return_value = iter([SimpleNamespace(encoding="utf_16")])
    monkeypatch.setattr("fused_engine.ingest.charset_normalizer.from_bytes", lambda _b: fake_matches)
    assert sniff_csv_charset(no_nul_non_utf8) == "cp1252"

    alpha_sql = build_source_view_select_sql(tmp_path / "a.parquet", ["alpha", "zeta"], {})
    assert "file_row_number + 1 AS __row" in alpha_sql
    assert "file_row_number=true" in alpha_sql
    frn_sql = build_source_view_select_sql(tmp_path / "b.parquet", ["FILE_ROW_NUMBER", "alpha"], {})
    assert 'row_number() OVER (ORDER BY "FILE_ROW_NUMBER", "alpha") AS __row' in frn_sql
    assert "file_row_number=true" not in frn_sql

    with ProjectStore(tmp_path / "proj_view_guards") as st:
        st.initialize_layout("ViewGuards")
        con = st.get_duckdb_connection()
        only_row_pq = st.sources_dir / "only_row.parquet"
        pq.write_table(pa.table({"__row": [1, 2]}), only_row_pq)
        with pytest.raises(ValueError, match="no columns"):
            register_source_view(st, "only_row", only_row_pq, con=con)

        upper_pq = st.sources_dir / "upper_col.parquet"
        pq.write_table(pa.table({"ID": [10, 20]}), upper_pq)
        register_source_view(st, "upper_col", upper_pq, con=con)
        assert con.execute('SELECT __row, "ID" FROM "src_upper_col" ORDER BY __row').fetchall() == [(1, 10), (2, 20)]


def test_sniff_csv_charset_rejects_mac_turkish_and_preserves_non_latin(tmp_path: Path) -> None:
    """Verify cp1252 high-byte CSVs do not false-positive as mac_turkish while real non-Latin CSVs still sniff accurately."""
    euro_mac_turkish = tmp_path / "euro_mac_turkish.csv"
    euro_mac_turkish.write_bytes(
        "id,col_name\n1,\u20ac_C\n2,\u20ac_0B\n3,\u20ac_AA\xda\n4,\u20ac_AAAAAAAAAAAAAAAAAAAA\n5,\u20ac_0\n".encode(
            "cp1252"
        )
    )
    assert sniff_csv_charset(euro_mac_turkish) == "cp1252"

    for fname, enc, text in (
        (
            "uk_cp1251.csv",
            "cp1251",
            "id,name,city\n1,Олександр Шевченко,Київ\n2,Наталія Коваленко,Львів\n"
            "3,Володимир Бондаренко,Одеса\n4,Ірина Ткаченко,Харків\n",
        ),
        (
            "ru_orgs_cp1251.csv",
            "cp1251",
            "id,org,city\n1,ФГУП НИИ,Москва\n2,\u041e\u0410\u041e РЖД,СПб\n3,ПАО СБЕРБАНК,Казань\n4,ГБОУ СОШ №123,Омск\n",
        ),
        (
            "he_cp1255.csv",
            "cp1255",
            'id,org,city\n1,חברת בע"מ,תל אביב\n2,משרד רה"מ,ירושלים\n3,בנק הפועלים בע"מ,חיפה\n4,צה"ל אגף,באר שבע\n',
        ),
        ("ar_cp1256.csv", "cp1256", "id,org,city\n1,ش.م.م النصر,القاهرة\n2,ش.م.ع الخليج,الرياض\n3,ذ.م.م السلام,دبي\n"),
    ):
        p = tmp_path / fname
        p.write_bytes(text.encode(enc))
        assert sniff_csv_charset(p) == enc


def test_reingest_preserves_none_truth_col_mappings_and_restores_backup(tmp_path: Path) -> None:
    """Verify IngestPipeline re-ingest preserves '__none__' truth_col & active column mappings, restores backup_pq before commit, and keeps data after commit."""
    v1_csv = tmp_path / "re_v1.csv"
    v2_csv = tmp_path / "re_v2.csv"
    v3_csv = tmp_path / "re_v3.csv"
    v1_csv.write_text("id,first,old_col,cluster\n1,Ada,x,c1\n2,Bob,y,c2\n", encoding="utf-8")
    v2_csv.write_text("id,first,cluster\n10,Eve,c9\n", encoding="utf-8")
    v3_csv.write_text("id,first,cluster\n99,Zoe,c8\n", encoding="utf-8")

    with ProjectStore(tmp_path / "proj_reingest") as store:
        store.initialize_layout("ReIngest")
        pipe = IngestPipeline(store)
        pipe.ingest_source("re_src", v1_csv, unique_id_col="id")
        store.update_config(
            lambda c: c["sources"][0].update(
                {"truth_col": "__" + "none__", "mapping": {"first": "given_name", "old_col": "legacy"}}
            )
        )

        pipe.ingest_source("re_src", v2_csv, unique_id_col="id")
        src_cfg = store.read_config()["sources"][0]
        assert src_cfg["truth_col"] == "__" + "none__"
        assert src_cfg["mapping"] == {"first": "given_name"}

        with (
            patch("fused_engine.ingest.register_source_view", side_effect=RuntimeError("view boom")),
            pytest.raises(RuntimeError, match="view boom"),
        ):
            pipe.ingest_source("re_src", v3_csv, unique_id_col="id")
        target_pq = store.sources_dir / "re_src.parquet"
        assert target_pq.is_file()
        assert pq.read_table(target_pq).to_pydict()["id"] == [10]
        assert list(store.sources_dir.glob("*.bak*")) == []

        with (
            patch("fused_engine.ingest.IngestSourceResult", side_effect=RuntimeError("post commit")),
            pytest.raises(RuntimeError, match="post commit"),
        ):
            pipe.ingest_source("re_src", v3_csv, unique_id_col="id")
        assert pq.read_table(target_pq).to_pydict()["id"] == [99]


def test_ingest_format_and_identifier_error_branches(tmp_path: Path) -> None:
    """Verify detect_file_format, validate_local_file_path, preview source validation, H-05 duplicate/null unique_id rejection, and identifier guards."""
    from fused_engine.ingest import UnsupportedFormatError, validate_local_file_path

    for bad_arg in ("", "a\0b", "CON.csv", str(tmp_path)):
        with pytest.raises(FuseProblemError):
            validate_local_file_path(bad_arg)

    with pytest.raises(FileNotFoundError):
        detect_file_format(tmp_path / "missing.csv")
    empty_f = tmp_path / "empty.csv"
    empty_f.write_bytes(b"")
    with pytest.raises(EmptyFileError):
        detect_file_format(empty_f)
    ole_f = tmp_path / "legacy.csv"
    ole_f.write_bytes(OLE2_MAGIC + b"12345678")
    with pytest.raises(LegacyExcelFormatError):
        detect_file_format(ole_f)
    unsup_f = tmp_path / "notes.json"
    unsup_f.write_text('{"a": 1}', encoding="utf-8")
    with pytest.raises(UnsupportedFormatError):
        detect_file_format(unsup_f)

    dup_csv = tmp_path / "dup_uid.csv"
    dup_csv.write_text("id,name\n1,Ada\n1,Bob\n", encoding="utf-8")
    null_csv = tmp_path / "null_uid.csv"
    null_csv.write_text("id,name\n1,Ada\n,Bob\n", encoding="utf-8")

    with ProjectStore(tmp_path / "proj_ing_errs") as store:
        store.initialize_layout("IngErrs")
        pipe = IngestPipeline(store)
        for bad_uid_csv in (dup_csv, null_csv):
            with pytest.raises(FuseProblemError) as exc_dup:
                pipe.ingest_source("dup_src", bad_uid_csv, unique_id_col="id")
            assert (exc_dup.value.status_code, exc_dup.value.code) == (422, "DUPLICATE_UNIQUE_ID")
            assert not (store.sources_dir / "dup_src.parquet").exists()

        # Ingesting with unique_id_col="__row" succeeds even when raw 'id' has duplicates
        row_uid_res = pipe.ingest_source("row_uid_src", dup_csv, unique_id_col="__row")
        assert row_uid_res.row_count == 2
        assert row_uid_res.unique_id_col == "__row"

        with pytest.raises(ValueError, match="Invalid source name"):
            pipe.ingest_source("bad-name!", unsup_f)
        with pytest.raises(FileNotFoundError):
            pipe.ingest_source("ok_name", tmp_path / "does_not_exist.csv")
        bad_ctx = SimpleNamespace(store=store, params={"name": "bad-name!", "file_path": str(unsup_f)})
        with pytest.raises(ValueError, match="Invalid source identifier"):
            run_ingest_job(bad_ctx)
        assert sniff_csv_charset(empty_f) == "utf-8"
        with pytest.raises(ValueError, match="Invalid source name"):
            get_source_preview(store, source_name="bad-name!")
        with pytest.raises(EmptyFileError):
            get_source_preview(store, file_path=empty_f)
        xls_f = tmp_path / "old.xls"
        xls_f.write_bytes(b"not_empty")
        for leg_f in (xls_f, ole_f):
            with pytest.raises(LegacyExcelFormatError):
                get_source_preview(store, file_path=leg_f)
        with pytest.raises(FuseProblemError):
            get_source_preview(store, file_path=unsup_f)


def test_copy_tabular_to_parquet_guards_preserve_insertion_order_for_file_row_number(
    ephemeral_duckdb_con: duckdb.DuckDBPyConnection, tmp_path: Path
) -> None:
    """Verify _copy_tabular_to_parquet toggles preserve_insertion_order=true around row_number() OVER () and restores false in finally."""
    from fused_engine.ingest import SourceFormat, _copy_tabular_to_parquet

    con = ephemeral_duckdb_con
    con.execute("SET preserve_insertion_order = false")
    seen_sql: list[str] = []

    class _SpyCon:
        def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
            seen_sql.append(sql)
            return con.execute(sql, *args, **kwargs)

    spy = _SpyCon()
    csv_f = tmp_path / "has_frn.csv"
    csv_f.write_text("file_row_number,name\n10,Ada\n20,Bob\n30,Carol\n", encoding="utf-8")
    out_pq = tmp_path / "has_frn.parquet"
    _copy_tabular_to_parquet(spy, csv_f, SourceFormat.CSV, None, ",", "utf-8", ["file_row_number", "name"], out_pq)

    assert "SET preserve_insertion_order = true" in seen_sql
    assert seen_sql[-1] == "SET preserve_insertion_order = false"
    assert con.execute("SELECT current_setting('preserve_insertion_order')").fetchone() == (False,)
    rows = con.execute(
        f"SELECT __row, file_row_number, name FROM read_parquet({out_pq.as_posix()!r}) ORDER BY __row"
    ).fetchall()
    assert rows == [(1, 10, "Ada"), (2, 20, "Bob"), (3, 30, "Carol")]

    # Restores preserve_insertion_order = false even when COPY fails
    seen_sql.clear()
    with pytest.raises(duckdb.Error):
        _copy_tabular_to_parquet(
            spy,
            tmp_path / "missing.csv",
            SourceFormat.CSV,
            None,
            ",",
            "utf-8",
            ["file_row_number", "name"],
            tmp_path / "err.parquet",
        )
    assert "SET preserve_insertion_order = true" in seen_sql
    assert seen_sql[-1] == "SET preserve_insertion_order = false"
    assert con.execute("SELECT current_setting('preserve_insertion_order')").fetchone() == (False,)

    # Without file_row_number column, preserve_insertion_order is not toggled
    seen_sql.clear()
    plain_csv = tmp_path / "plain.csv"
    plain_csv.write_text("id,name\n1,Ada\n2,Bob\n", encoding="utf-8")
    _copy_tabular_to_parquet(
        spy, plain_csv, SourceFormat.CSV, None, ",", "utf-8", ["id", "name"], tmp_path / "plain.parquet"
    )
    assert not any("preserve_insertion_order" in s for s in seen_sql)

    # Nested/concurrent refcount keeps preserve_insertion_order=true until outermost exits and suppresses finally errors
    from fused_engine.ingest import _preserve_insertion_order

    seen_sql.clear()
    with _preserve_insertion_order(spy):
        assert con.execute("SELECT current_setting('preserve_insertion_order')").fetchone() == (True,)
        with _preserve_insertion_order(spy):
            assert seen_sql.count("SET preserve_insertion_order = true") == 1
        assert con.execute("SELECT current_setting('preserve_insertion_order')").fetchone() == (True,)
    assert seen_sql.count("SET preserve_insertion_order = false") == 1
    assert con.execute("SELECT current_setting('preserve_insertion_order')").fetchone() == (False,)

    class _FailResetCon:
        def execute(self, sql: str) -> None:
            if "false" in sql:
                raise duckdb.Error("closed")

    with pytest.raises(RuntimeError, match="inner"), _preserve_insertion_order(_FailResetCon()):
        raise RuntimeError("inner")


def test_f053_validate_local_file_path_rejects_unc_and_device_before_resolve(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify F-053: validate_local_file_path and _resolve_ingest_source_path reject UNC/mixed-slash/device prefixes before expanduser/realpath/exists."""
    from fused_engine.ingest import _resolve_ingest_source_path, validate_local_file_path

    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Filesystem expanduser/realpath/exists must not run on UNC or device paths")

    bad_paths = (
        r"\\evil\share\data.csv",
        "//evil/share/data.csv",
        r"\/evil\share\data.csv",
        r"/\evil/share/data.csv",
        r"\\?\UNC\evil\share\data.csv",
        r"\/?\UNC\evil\share\data.csv",
        r"\\.\pipe\data.csv",
        r"\??\UNC\evil\share\data.csv",
        r"\??\C:\data.csv",
    )
    with monkeypatch.context() as mp:
        mp.setattr(os.path, "expanduser", _boom)
        mp.setattr(os.path, "realpath", _boom)
        mp.setattr(Path, "exists", _boom)
        for bad in bad_paths:
            with pytest.raises(FuseProblemError) as exc_info:
                validate_local_file_path(bad)
            assert exc_info.value.status_code == 400
            assert exc_info.value.code == "INVALID_FILE_PATH"
            with pytest.raises(ValueError, match="UNC or Windows device"):
                _resolve_ingest_source_path("people", bad)

    # Post-resolve guard catches symlinks that resolve to UNC paths before exists()
    with monkeypatch.context() as mp:
        mp.setattr(os.path, "expanduser", lambda p: str(p))
        mp.setattr(os.path, "realpath", lambda _p: r"\\evil\share\resolved.csv")
        mp.setattr(Path, "exists", _boom)
        with pytest.raises(FuseProblemError) as exc_post:
            validate_local_file_path("local_link.csv")
        assert exc_post.value.code == "INVALID_FILE_PATH"
        with pytest.raises(ValueError, match=r"local drive|local filesystem"):
            _resolve_ingest_source_path("people", "local_link.csv")


def test_f090_f091_reingest_clears_norm_counts_hydrated_views_and_uses_update_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F-091 (re-ingest clears stale norm_<src> count in SQLite & _hydrated_views) and F-090 (_catalog_source uses store.update_config)."""
    from fused_engine.storage.models import Meta

    c1 = tmp_path / "v1.csv"
    c2 = tmp_path / "v2.csv"
    c1.write_text("id,name\n1,Ada\n2,Bob\n", encoding="utf-8")
    c2.write_text("id,name\n1,Ada\n2,Bob\n3,Carol\n4,Dave\n5,Eve\n", encoding="utf-8")

    with ProjectStore(tmp_path / "proj_f091") as st:
        st.initialize_layout("F091")
        pipe = IngestPipeline(st)
        pipe.ingest_source("people", c1, unique_id_col="id")

        # Simulate completed normalize + profile artifacts hydrated & cached in SQLite
        norm_pq = st.cache_dir / "norm_people.parquet"
        pq.write_table(pa.table({"__row": [1, 2], "id": [1, 2], "name": ["ada", "bob"]}), norm_pq)
        con = st.get_duckdb_connection()
        con.execute(f"CREATE OR REPLACE VIEW norm_people AS SELECT * FROM read_parquet('{norm_pq.as_posix()}')")
        st.update_table_count("norm_people", 2)
        st._hydrated_views.update({"src_people", "norm_people", "profile_people"})
        assert st.get_table_count("norm_people") == 2

        # Spy on update_config (F-090) and ensure concurrent config mutations are preserved
        upd_calls = 0
        orig_update = st.update_config

        def _spy_update(mutator: Any) -> Any:
            nonlocal upd_calls
            upd_calls += 1
            return orig_update(mutator)

        monkeypatch.setattr(st, "update_config", _spy_update)
        st.update_config(lambda cfg: cfg.__setitem__("custom_flag", "keep_me"))
        upd_calls = 0

        res = pipe.ingest_source("people", c2, unique_id_col="id")
        assert res.row_count == 5
        assert upd_calls == 1
        assert st.read_config().get("custom_flag") == "keep_me"

        # F-091: norm_people & profile_people removed from _hydrated_views and SQLite meta.table_counts_json
        assert "norm_people" not in st._hydrated_views
        assert "profile_people" not in st._hydrated_views
        assert "src_people" in st._hydrated_views
        assert st.get_table_count("norm_people") is None
        assert st.get_table_count("people") == 5
        assert st.get_table_count("src_people") == 5
        with st.get_sqlite_session() as sess:
            meta = sess.get(Meta, 1)
            assert meta is not None
            counts = meta.table_counts_json or {}
            assert "norm_people" not in counts
            assert counts["people"] == 5
            assert counts["src_people"] == 5


def test_ensure_excel_extension_already_loaded_bool_strict_and_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ensure_excel_extension short-circuits only on exact True, rejects int truthies (1, 2), and checks SHA-256."""
    import fused_engine.ingest as ingest_mod
    import fused_engine.storage.duckdb_runtime as duckdb_rt

    def _make_probe_con(fetched: Any) -> tuple[list[str], Any]:
        seen: list[str] = []

        class _ProbeCon:
            def execute(self, sql: str, _params: Any = None) -> Any:
                seen.append(sql)
                return SimpleNamespace(fetchone=lambda: fetched)

        return seen, _ProbeCon()

    seen_true, con_true = _make_probe_con((True,))
    monkeypatch.setattr(ingest_mod, "_find_bundled_extension_dir", lambda: None)
    ensure_excel_extension(con_true, "excel")
    assert len(seen_true) == 1
    assert not any("LOAD " in q for q in seen_true)

    for non_true_row in (None, (), (False,), (1,), (2,)):
        _, probe_con = _make_probe_con(non_true_row)
        with pytest.raises(CorruptedFileError, match="not found"):
            ensure_excel_extension(probe_con, "excel")

    tampered = tmp_path / "ext_tampered"
    tampered.mkdir()
    (tampered / "excel.duckdb_extension").write_bytes(b"corrupt")
    monkeypatch.setattr(ingest_mod, "_find_bundled_extension_dir", lambda: tampered)
    monkeypatch.setattr(duckdb_rt, "duckdb_platform_dir", lambda: "windows_amd64")
    monkeypatch.delenv("FUSED_APPDIR", raising=False)
    _, con_false = _make_probe_con((False,))
    with pytest.raises(FuseProblemError) as exc_info:
        ensure_excel_extension(con_false, "excel")
    assert exc_info.value.code == "DUCKDB_EXTENSION_CHECKSUM_MISMATCH"


def test_f010_preserve_insertion_order_isolated_across_distinct_duckdb_instances(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F-010: concurrent file_row_number ingests on distinct ProjectStore/DuckDB instances isolate preserve_insertion_order."""
    import concurrent.futures
    import threading

    csv_a = tmp_path / "frn_a.csv"
    csv_b = tmp_path / "frn_b.csv"
    csv_a.write_text("file_row_number,name\n1,Ada\n2,Bob\n", encoding="utf-8")
    csv_b.write_text("file_row_number,name\n10,Cara\n20,Dan\n", encoding="utf-8")

    with (
        ProjectStore.open_project(tmp_path / "proj_a") as store_a,
        ProjectStore.open_project(tmp_path / "proj_b") as store_b,
    ):
        con_a = store_a.get_duckdb_connection()
        con_b = store_b.get_duckdb_connection()
        con_a.execute("SET preserve_insertion_order = false")
        con_b.execute("SET preserve_insertion_order = false")

        orig_exec_a = store_a.get_duckdb_cursor
        orig_exec_b = store_b.get_duckdb_cursor
        b_entered = threading.Event()
        a_entered = threading.Event()
        observed_b_setting: list[bool] = []

        class _GateCursor:
            def __init__(self, inner: Any, is_a: bool) -> None:
                self._inner = inner
                self._is_a = is_a

            def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
                res = self._inner.execute(sql, *args, **kwargs)
                if "SET preserve_insertion_order = true" in sql and self._is_a:
                    a_entered.set()
                    b_entered.wait(timeout=5.0)
                elif "COPY (" in sql and not self._is_a:
                    a_entered.wait(timeout=5.0)
                    row = self._inner.execute("SELECT current_setting('preserve_insertion_order')").fetchone()
                    observed_b_setting.append(bool(row[0]) if row else False)
                    b_entered.set()
                return res

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

        with monkeypatch.context() as mp:
            mp.setattr(store_a, "get_duckdb_cursor", lambda: _GateCursor(orig_exec_a(), True))
            mp.setattr(store_b, "get_duckdb_cursor", lambda: _GateCursor(orig_exec_b(), False))
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fa = pool.submit(IngestPipeline(store_a).ingest_source, "sa", csv_a, "file_row_number")
                fb = pool.submit(IngestPipeline(store_b).ingest_source, "sb", csv_b, "file_row_number")
                fa.result(timeout=10.0)
                fb.result(timeout=10.0)

        assert observed_b_setting == [True]
        assert con_a.execute("SELECT current_setting('preserve_insertion_order')").fetchone() == (False,)
        assert con_b.execute("SELECT current_setting('preserve_insertion_order')").fetchone() == (False,)


def test_encoding_sniff_boundaries_and_cp1252_leading_ff(tmp_path: Path) -> None:
    """Verify 64 KiB sniffing boundaries, latin-1/PAR1 fallback, short UTF-8 prefix, and 0xFF leading cp1252."""
    p_64k_bad = tmp_path / "at_65536.csv"
    p_64k_bad.write_bytes(b"a" * 65535 + b"\xff")
    assert sniff_csv_charset(p_64k_bad) != "utf-8"

    p_past_64k = tmp_path / "past_65536.csv"
    p_past_64k.write_bytes(b"a" * 65536 + b"\xff")
    assert sniff_csv_charset(p_past_64k) == "utf-8"

    p_short_u8 = tmp_path / "short_u8.csv"
    p_short_u8.write_bytes("id,x\n1,\u00e9\n".encode())
    assert sniff_csv_charset(p_short_u8) == "utf-8"

    p_bad_start = tmp_path / "bad_start.csv"
    p_bad_start.write_bytes(b"id,x\n1,\xff\n")
    assert sniff_csv_charset(p_bad_start) == "cp1252"

    p_bad_cont = tmp_path / "bad_cont.csv"
    p_bad_cont.write_bytes(b"id,x\n1,\xc3\x28\n")
    assert sniff_csv_charset(p_bad_cont) == "cp1252"

    p_lat1 = tmp_path / "raw_lat1.csv"
    p_lat1.write_bytes(b"id,x\n1,\x81\n")
    assert sniff_csv_charset(p_lat1) == "latin-1"

    p_par1 = tmp_path / "par1_header.csv"
    p_par1.write_bytes(PARQUET_MAGIC + b"\xe9\n")
    assert sniff_csv_charset(p_par1) == "utf-8"

    p_ff = tmp_path / "lead_ff.csv"
    p_ff.write_bytes(
        b"\xf0\x9f\x98\x80id,name\n" + "".join(f"{i},ok\n" for i in range(9000)).encode("ascii") + b"9000,Ren\xe9\n"
    )
    with ProjectStore(":memory:", in_memory=True) as st:
        st.initialize_layout("LeadFF")
        pv = get_source_preview(st, file_path=p_ff, limit=5)
        assert pv.total_rows == 9001


def test_maybe_transcode_csv_truncation_bom_tail_and_cleanup(tmp_path: Path) -> None:
    """Verify maybe_transcode_csv BOM stripping, exact/partial max_bytes truncation, tail flush, and error cleanup."""
    pq_file = tmp_path / "data.parquet"
    pq_file.write_bytes(PARQUET_MAGIC)
    assert maybe_transcode_csv(pq_file, SourceFormat.PARQUET, "utf-16be") == (pq_file, "utf-16be", None)

    u16_file = tmp_path / "be_bom.csv"
    u16_payload = b"\xfe\xff" + "id,v\n1,alpha\n2,beta\n".encode("utf-16-be")
    u16_file.write_bytes(u16_payload)

    tdir = tmp_path / "tdir"
    tdir.mkdir()
    with pytest.raises(CorruptedFileError, match="Unsupported CSV encoding"):
        maybe_transcode_csv(u16_file, SourceFormat.CSV, "no-such-codec-xyz", temp_dir=tdir)
    assert list(tdir.iterdir()) == []

    eff_full, enc_full, tmp_full = maybe_transcode_csv(
        u16_file, SourceFormat.CSV, "utf-16be", max_bytes=len(u16_payload), temp_dir=tdir
    )
    assert tmp_full is not None
    assert enc_full == "utf-8"
    txt_full = eff_full.read_text(encoding="utf-8")
    assert not txt_full.startswith("\ufeff")
    assert txt_full == "id,v\n1,alpha\n2,beta\n"
    tmp_full.unlink()

    eff_cut, _, tmp_cut = maybe_transcode_csv(
        u16_file, SourceFormat.CSV, "utf-16be", max_bytes=len(u16_payload) - 4, temp_dir=tdir
    )
    assert tmp_cut is not None
    assert eff_cut.read_text(encoding="utf-8") == "id,v\n1,alpha\n"
    tmp_cut.unlink()

    eff_nonl, _, tmp_nonl = maybe_transcode_csv(u16_file, SourceFormat.CSV, "utf-16be", max_bytes=6, temp_dir=tdir)
    assert tmp_nonl is not None
    assert eff_nonl.read_text(encoding="utf-8") == "id"
    tmp_nonl.unlink()

    odd_u16 = tmp_path / "odd_tail.csv"
    odd_u16.write_bytes(b"\xfe\xff" + "id\n".encode("utf-16-be") + b"\x00")
    eff_odd, _, tmp_odd = maybe_transcode_csv(odd_u16, SourceFormat.CSV, "utf-16be", temp_dir=tdir)
    assert tmp_odd is not None
    assert eff_odd.read_text(encoding="utf-8") == "id\n\ufffd"
    tmp_odd.unlink()


@pytest.mark.parametrize(
    ("fmt", "kwargs", "expected_sql"),
    [
        (SourceFormat.CSV, {}, "read_csv('__P__', header=true, auto_detect=true, null_padding=true, parallel=false)"),
        (
            SourceFormat.TSV,
            {},
            "read_csv('__P__', header=true, auto_detect=true, null_padding=true, parallel=false, delim='\\t')",
        ),
        (
            SourceFormat.CSV,
            {"delimiter": "|", "header": False, "null_padding": False, "parallel": True, "encoding": "utf-8"},
            "read_csv('__P__', header=false, auto_detect=true, null_padding=false, parallel=true, delim='|')",
        ),
        (
            SourceFormat.CSV,
            {"encoding": "utf-16le"},
            "read_csv('__P__', header=true, auto_detect=true, null_padding=true, parallel=false, encoding='utf-16')",
        ),
        (
            SourceFormat.CSV,
            {"encoding": "latin-1"},
            "read_csv('__P__', header=true, auto_detect=true, null_padding=true, parallel=false, encoding='latin-1')",
        ),
        (
            SourceFormat.XLSX,
            {"sheet": "S1", "header": False, "all_varchar": True},
            "read_xlsx('__P__', header=false, sheet='S1', all_varchar=true)",
        ),
        (SourceFormat.PARQUET, {}, "read_parquet('__P__')"),
    ],
)
def test_build_read_sql_exact_clauses(
    tmp_path: Path, fmt: SourceFormat, kwargs: dict[str, Any], expected_sql: str
) -> None:
    """Verify build_read_sql emits exact DuckDB SQL clauses and rejects invalid formats."""
    f = tmp_path / "sample.dat"
    f.write_bytes(b"x")
    pos = f.resolve().as_posix()
    assert build_read_sql(f, fmt, **kwargs) == expected_sql.replace("__P__", pos)


def test_formats_sanitize_and_xlsx_sheets_bounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify sanitize_column_name(s), build_read_sql error guard, and get_xlsx_sheets byte bounds."""
    assert sanitize_column_name("", 3) == "column_3"
    assert sanitize_column_name("'") == "'"
    assert sanitize_column_name('"unclosed') == '"unclosed'
    assert sanitize_column_name("'  '", 2) == "column_2"
    assert sanitize_column_names(["x", "x", "x", "__row"]) == ["x", "x_2", "x_3", "__row_2"]

    with pytest.raises(UnsupportedFormatError, match="Unsupported format"):
        build_read_sql(tmp_path / "x.csv", "json")  # type: ignore[arg-type]

    xlsx_exact = tmp_path / "exact_limit.xlsx"
    xml_body = b'<workbook><sheets><sheet name="Main" sheetId="1"/></sheets></workbook>'
    _make_xlsx_with_workbook_xml(xlsx_exact, xml_body)
    import fused_engine.ingest as ingest_mod

    monkeypatch.setattr(ingest_mod, "_MAX_WORKBOOK_XML_BYTES", len(xml_body))
    assert get_xlsx_sheets(xlsx_exact) == ["Main"]

    xlsx_over = tmp_path / "over_limit.xlsx"
    _make_xlsx_with_workbook_xml(xlsx_over, xml_body + b" ")
    with pytest.raises(CorruptedFileError, match="exceeds 16 MiB limit"):
        get_xlsx_sheets(xlsx_over)

    bad_zip = tmp_path / "bad_zip.xlsx"
    bad_zip.write_bytes(b"not-a-zip")
    with pytest.raises(CorruptedFileError, match="Failed to inspect XLSX"):
        get_xlsx_sheets(bad_zip)


def test_formats_inspect_source_and_open_source_sql_fallbacks(tmp_path: Path) -> None:
    """Verify inspect_source sheet errors, TSV delimiter, and open_source_sql encoding/temp_dir handling."""
    xlsx_exact = tmp_path / "exact_ok.xlsx"
    _make_xlsx_with_workbook_xml(xlsx_exact, b'<workbook><sheets><sheet name="Main" sheetId="1"/></sheets></workbook>')
    hidden_xlsx = tmp_path / "hidden_only.xlsx"
    _make_xlsx_with_workbook_xml(
        hidden_xlsx, b'<workbook><sheets><sheet name="Hid" sheetId="1" state="hidden"/></sheets></workbook>'
    )
    con = duckdb.connect(":memory:")
    try:
        ensure_excel_extension(con)
        with pytest.raises(EmptyFileError, match="no visible sheets"):
            inspect_source(con, hidden_xlsx)
        with pytest.raises(SheetNotFoundError, match="not found"):
            inspect_source(con, xlsx_exact, sheet="Missing")

        tsv_p = tmp_path / "sample.tsv"
        tsv_p.write_text("id\tname\n1\tAda\n", encoding="utf-8")
        fmt, cols, sh, delim, enc = inspect_source(con, tsv_p)
        assert (fmt, cols, sh, delim, enc) == (SourceFormat.TSV, ["id", "name"], None, "\t", "utf-8")

        bad_u8 = tmp_path / "bad_u8.csv"
        bad_u8.write_bytes(
            b"id,name\n1,"
            + b"x" * 20
            + b"\n"
            + "".join(f"{i},ok\n" for i in range(2, 4000)).encode("ascii")
            + b"4000,\xe9\n"
        )
        with pytest.raises(CorruptedFileError), open_source_sql(con, bad_u8, encoding="utf-8"):
            pass

        with ProjectStore(tmp_path / "p_open_td") as st:
            st.initialize_layout("OpenTD")
            if st.temp_dir.exists():
                for p in st.temp_dir.iterdir():
                    p.unlink()
                st.temp_dir.rmdir()
            u16_p = tmp_path / "u16_open.csv"
            u16_p.write_bytes(b"\xfe\xff" + "id,name\n1,Ada\n".encode("utf-16-be"))
            with open_source_sql(con, u16_p, st) as (f_fmt, f_sql):
                assert f_fmt == SourceFormat.CSV
                assert "read_csv" in f_sql
            assert st.temp_dir.is_dir()
            assert list(st.temp_dir.glob("fused_enc_*")) == []
    finally:
        con.close()


def test_views_effective_dir_and_validate_uid_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify get_effective_sources_dir, validate_local_file_path expanduser, and validate_unique_id_column."""
    expected_mem_dir = Path(tempfile.gettempdir()) / "fused_in_memory" / "sources"
    assert get_effective_sources_dir(SimpleNamespace(in_memory=True, sources_dir=tmp_path)) == expected_mem_dir
    assert get_effective_sources_dir(SimpleNamespace(in_memory=False, sources_dir=":memory:")) == expected_mem_dir
    disk_sdir = tmp_path / "custom_disk_sdir"
    assert get_effective_sources_dir(SimpleNamespace(in_memory=False, sources_dir=disk_sdir)) == disk_sdir
    assert disk_sdir.is_dir()

    tilde_csv = tmp_path / "tilde_real.csv"
    tilde_csv.write_text("id,name\n1,Ada\n", encoding="utf-8")
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    assert validate_local_file_path("~/tilde_real.csv", label="Custom file") == tilde_csv.resolve()

    with pytest.raises(FuseProblemError, match="Custom file path cannot be empty"):
        validate_local_file_path("   ", label="Custom file")

    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE uid_tbl (id INT); INSERT INTO uid_tbl VALUES (1), (1), (2), (NULL)")
        validate_unique_id_column(con, "uid_tbl", "")
        validate_unique_id_column(con, "uid_tbl", "__row")
        with pytest.raises(FuseProblemError) as exc_uid:
            validate_unique_id_column(con, "uid_tbl", "id")
        assert "1 NULL and 1 duplicate values across 4 rows" in exc_uid.value.detail
    finally:
        con.close()

    assert resolve_unique_id_col("id", ["name"]) == "__row"
    assert resolve_unique_id_col("__row", ["__row", "id"]) == "__row"
    assert resolve_unique_id_col("id", ["id", "name"]) == "id"


def test_views_resolve_target_source_and_invalidate_caches(tmp_path: Path) -> None:
    """Verify resolve_target_source disk/profile fallbacks and invalidate_source_caches lock-free path."""
    with ProjectStore(tmp_path / "p_res_tgt") as st:
        st.initialize_layout("ResolveTarget")
        pcon = st.get_duckdb_connection()
        pq.write_table(pa.table({"id": [1]}), st.sources_dir / "default.parquet")
        pq.write_table(pa.table({"id": [2]}), st.sources_dir / "sole_real.parquet")
        assert resolve_target_source(st, "sole_real") == "sole_real"
        assert resolve_target_source(st, "default") == "sole_real"

        pcon.execute("CREATE VIEW profile_default AS SELECT 'id' AS column_name")
        assert resolve_target_source(st, "default", include_profile_cache=False) == "sole_real"
        assert resolve_target_source(st, "default", include_profile_cache=True) == "default"

        pq.write_table(pa.table({"id": [3]}), st.sources_dir / "second_real.parquet")
        assert resolve_target_source(st, "default") == "default"

        pcon.execute("CREATE VIEW src_default AS SELECT 1 AS id")
        assert resolve_target_source(st, "default") == "default"

        norm_pq = st.cache_dir / "norm_sole_real.parquet"
        norm_pq.write_bytes(b"stale")
        fake_st = SimpleNamespace(
            in_memory=False, cache_dir=st.cache_dir, _hydrated_views={"norm_sole_real"}, _lock=None
        )
        invalidate_source_caches(fake_st, pcon, "sole_real")
        assert not norm_pq.exists()
        assert "norm_sole_real" not in fake_st._hydrated_views

        register_source_view(st, "sole_real", st.sources_dir / "sole_real.parquet")
        assert st.get_duckdb_connection().execute("SELECT id FROM src_sole_real").fetchall() == [(2,)]


def test_preview_clamping_counts_and_relative_catalog(tmp_path: Path) -> None:
    """Verify get_source_preview limit/offset clamping, CSV count queries, 1-byte CSV, and relative disk catalog paths."""
    one_byte = tmp_path / "one.csv"
    one_byte.write_bytes(b"a")

    csv_big = tmp_path / "rows_1005.csv"
    csv_big.write_text("id,val\n" + "".join(f"{i},v{i}\n" for i in range(1005)), encoding="utf-8")

    csv_small = tmp_path / "small.csv"
    csv_small.write_text("id,val\n1,a\n2,b\n3,c\n", encoding="utf-8")

    xlsx_one = tmp_path / "one_row.xlsx"
    con0 = duckdb.connect(":memory:")
    try:
        ensure_excel_extension(con0)
        con0.execute(f"COPY (SELECT 1 AS id, 'x' AS v) TO '{xlsx_one.as_posix()}' (FORMAT xlsx, HEADER true)")
    finally:
        con0.close()

    with ProjectStore(tmp_path / "p_prev_bnd") as st:
        st.initialize_layout("PrevBnd")
        assert get_source_preview(st, file_path=one_byte).columns == ["a"]
        assert len(get_source_preview(st, file_path=csv_big, limit=0, offset=-10).rows) == 1
        assert len(get_source_preview(st, file_path=csv_big, limit=5000).rows) == 1000
        assert len(get_source_preview(st, file_path=csv_big).rows) == 50
        assert get_source_preview(st, file_path=csv_small, limit=5, offset=0).total_rows == 3
        assert get_source_preview(st, file_path=csv_small, limit=5, offset=1).total_rows == 3
        assert get_source_preview(st, file_path=csv_small, limit=2, offset=0).total_rows == 3
        assert get_source_preview(st, file_path=xlsx_one, limit=5, offset=0).total_rows == 1

        rel_csv = st.project_dir / "rel_data.csv"
        rel_csv.write_text("id,name\n1,Ada\n2,Bob\n", encoding="utf-8")
        st.write_config({**st.read_config(), "sources": [{"name": "rel_src", "file_path": "rel_data.csv"}]})
        pv_rel = get_source_preview(st, "rel_src", limit=5)
        assert pv_rel.total_rows == 2
        assert st.get_table_count("rel_src") == 2

        st.get_duckdb_connection().execute("CREATE VIEW src_cnt_src AS SELECT 1 AS id")
        st.update_table_count("src_cnt_src", 77)
        assert get_source_preview(st, "src_cnt_src") is not None
        st.update_table_count("src_cnt_only", 88)
        st.get_duckdb_connection().execute("CREATE VIEW src_cnt_only AS SELECT 1 AS id")
        assert get_source_preview(st, "cnt_only").total_rows == 88

        mixed_xlsx = tmp_path / "mixed_prev.xlsx"
        _write_mixed_and_hidden_xlsx(mixed_xlsx)
        pv_mix = get_source_preview(st, file_path=mixed_xlsx, limit=10, offset=2050)
        assert pv_mix.columns == ["id", "zip", "amt"]
        assert pv_mix.rows[-1]["zip"] == "ABC-99"
        assert pv_mix.total_rows == 2054

        pq.write_table(pa.table({"id": [1, 2], "v": ["a", "b"]}), st.sources_dir / "pq_fallback.parquet")
        st.get_duckdb_connection().execute('DROP VIEW IF EXISTS "src_pq_fallback"')
        pv_pq = get_source_preview(st, "pq_fallback", limit=5)
        assert pv_pq.total_rows == 2


def test_pipeline_multiline_xlsx_types_steps_and_truth_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify multiline CSV parallel fallback, XLSX BIGINT/DOUBLE rules, _step_done, and truth_col priority."""
    csv_multi = tmp_path / "multiline.csv"
    csv_multi.write_text('id,bio\n1,"line1\nline2"\n2,"ok"\n', encoding="utf-8")

    xlsx_frn = tmp_path / "frn_dbl.xlsx"
    con0 = duckdb.connect(":memory:")
    try:
        ensure_excel_extension(con0)
        con0.execute(
            f"COPY (SELECT 10 AS file_row_number, 1.0::DOUBLE AS exact_i, 1.5::DOUBLE AS frac_d, 9007199254740992.0::DOUBLE AS big_d) "
            f"TO '{xlsx_frn.as_posix()}' (FORMAT xlsx, HEADER true)"
        )
    finally:
        con0.close()

    with ProjectStore(tmp_path / "p_pipe_bnd") as st:
        st.initialize_layout("PipeBnd")
        pipe = IngestPipeline(st)
        res_multi = pipe.ingest_source("multi_src", csv_multi, unique_id_col="id")
        assert isinstance(res_multi, IngestSourceResult)
        assert (res_multi.row_count, res_multi.column_count, res_multi.unique_id_col) == (2, 3, "id")
        assert res_multi.duration_ms >= 0

        res_frn = pipe.ingest_source("xlsx_frn", xlsx_frn, unique_id_col="file_row_number")
        assert (res_frn.schema["exact_i"], res_frn.schema["frac_d"], res_frn.schema["big_d"]) == (
            "BIGINT",
            "DOUBLE",
            "DOUBLE",
        )
        pcon = st.get_duckdb_connection()
        assert pcon.execute('SELECT "__row", file_row_number FROM "src_xlsx_frn"').fetchall() == [(1, 10)]
        assert (
            pcon.execute(
                "SELECT table_name FROM information_schema.tables WHERE starts_with(table_name, '__xlsx_stg_')"
            ).fetchall()
            == []
        )

        gt_csv = tmp_path / "gt_prio.csv"
        gt_csv.write_text("id,__fuse_truth_cluster,ground_truth,cluster\n1,a,b,c\n", encoding="utf-8")
        with st.get_sqlite_session() as sess:
            sess.add(Job(id="j_step", kind="import", status="running"))
            sess.commit()
        ctx = JobContext("j_step", "import", {}, st, threading.Event())
        prog_calls: list[tuple[int, int, int | None, int | None]] = []
        monkeypatch.setattr(
            ctx,
            "report_progress",
            lambda units_done, units_total, eta_s=None, rows_out=None: prog_calls.append(
                (units_done, units_total, eta_s, rows_out)
            ),
        )
        pipe.ingest_source("gt_src", gt_csv, unique_id_col="id", job_ctx=ctx)
        assert prog_calls == [(1, 3, None, 1), (2, 3, None, 1), (3, 3, 0, 1)]
        gt_entry = next(s for s in st.read_config()["sources"] if s["name"] == "gt_src")
        assert gt_entry["truth_col"] == "cluster"
        assert gt_entry["file_size_bytes"] > 0


def test_pipeline_truth_priority_preserve_order_id_ref_and_job_submit(tmp_path: Path) -> None:
    """Verify ground_truth priority, non-weakref scope_key order isolation, and run_ingest_job profiling dispatch."""
    import fused_engine.ingest as ingest_mod

    gt2_csv = tmp_path / "gt_prio2.csv"
    gt2_csv.write_text("id,__fuse_truth_cluster,ground_truth\n1,a,b\n", encoding="utf-8")
    gt_re = tmp_path / "gt_re.csv"
    gt_re.write_text("id,cluster\n1,x\n", encoding="utf-8")
    no_col_csv = tmp_path / "empty_hdr.csv"
    no_col_csv.write_text("\n", encoding="utf-8")

    with ProjectStore(tmp_path / "p_pipe_gt") as st:
        st.initialize_layout("PipeGT")
        pipe = IngestPipeline(st)
        pipe.ingest_source("gt_src2", gt2_csv, unique_id_col="id")
        gt2_entry = next(s for s in st.read_config()["sources"] if s["name"] == "gt_src2")
        assert gt2_entry["truth_col"] == "ground_truth"

        pipe.ingest_source("gt_src2", gt_re, unique_id_col="id")
        gt2_re_entry = next(s for s in st.read_config()["sources"] if s["name"] == "gt_src2")
        assert gt2_re_entry["truth_col"] == "cluster"

        with st.get_sqlite_session() as sess:
            sess.add(Job(id="j_gt", kind="import", status="running"))
            sess.commit()
        with patch("fused_engine.ingest.submit_profile_job") as mock_sub:
            run_ingest_job(
                JobContext("j_gt", "import", {"name": "job_gt", "file_path": str(gt_re)}, st, threading.Event())
            )
            mock_sub.assert_called_once_with(st, "job_gt")

        con = st.get_duckdb_connection()
        con.execute("SET preserve_insertion_order = false")
        with ingest_mod._preserve_insertion_order(con, scope_key=123456):
            assert con.execute("SELECT current_setting('preserve_insertion_order')").fetchone() == (True,)
        assert con.execute("SELECT current_setting('preserve_insertion_order')").fetchone() == (False,)

        with (
            patch(
                "fused_engine.ingest.pipeline.inspect_source", return_value=(SourceFormat.CSV, [], None, None, "utf-8")
            ),
            pytest.raises(CorruptedFileError, match="no columns"),
        ):
            pipe.ingest_source("bad_hdr", gt_re, unique_id_col="id")


def test_ingest_formats_constants_quotes_xml_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill surviving mutants in formats.py for constants, column quotes, expat XML parsing, and XLSX fallbacks."""
    import fused_engine.ingest as ing_pkg
    import fused_engine.ingest.formats as ing_fmt

    assert ing_fmt._MAX_WORKBOOK_XML_BYTES == 16 * 1024 * 1024
    assert sanitize_column_name("") == "column_0"
    assert sanitize_column_name('""', 5) == "column_5"
    assert sanitize_column_name('"ab"') == "ab"
    assert sanitize_column_name("'a\"") == "'a\""
    assert sanitize_column_names(["x", "x", "x", "x"]) == ["x", "x_2", "x_3", "x_4"]

    assert ing_fmt._store_temp_dir(SimpleNamespace(temp_dir=tmp_path / "td")) is None
    nested_td = tmp_path / "nested_a" / "nested_b" / "td"
    assert ing_fmt._store_temp_dir(SimpleNamespace(in_memory=False, temp_dir=nested_td)) == nested_td
    assert nested_td.is_dir()

    upper_xls = tmp_path / "UPPER.XLS"
    upper_xls.write_bytes(b"plain text")
    with pytest.raises(LegacyExcelFormatError):
        detect_file_format(upper_xls)

    odd_xml = (
        b'<workbook><sheets> <a name="TrapA"/><z name="TrapZ"/><sheet name="Real" sheetId="1"/></sheets></workbook>'
    )
    assert len(odd_xml) % 2 == 1
    xlsx_odd = tmp_path / "odd_tags.xlsx"
    _make_xlsx_with_workbook_xml(xlsx_odd, odd_xml)
    with monkeypatch.context() as mp:
        mp.setattr(ing_pkg, "_MAX_WORKBOOK_XML_BYTES", len(odd_xml))
        assert get_xlsx_sheets(xlsx_odd) == ["Real"]
    xlsx_odd_over = tmp_path / "odd_over.xlsx"
    _make_xlsx_with_workbook_xml(xlsx_odd_over, odd_xml + b" ")
    with monkeypatch.context() as mp:
        mp.setattr(ing_pkg, "_MAX_WORKBOOK_XML_BYTES", len(odd_xml))
        with pytest.raises(CorruptedFileError, match="exceeds 16 MiB limit"):
            get_xlsx_sheets(xlsx_odd_over)

    xlsx_trunc = tmp_path / "trunc.xlsx"
    _make_xlsx_with_workbook_xml(xlsx_trunc, b'<workbook><sheets><sheet name="A"')
    with pytest.raises(CorruptedFileError, match="Failed to inspect XLSX"):
        get_xlsx_sheets(xlsx_trunc)


def test_ingest_formats_read_sql_and_describe_fallbacks(tmp_path: Path) -> None:
    """Kill mutants in build_read_sql, _is_xlsx_cell_error, _describe_read_cols, and inspect_source."""
    import fused_engine.ingest.formats as ing_fmt

    sample = tmp_path / "sample.dat"
    sample.write_bytes(b"a,b\n1,2\n")
    pos = sample.resolve().as_posix()
    assert "delim='\\t'" in build_read_sql(sample, SourceFormat("ts" + "v"))
    assert "encoding='windows-1252'" in build_read_sql(sample, SourceFormat.CSV, encoding="windows-1252")
    assert "read_xlsx" in build_read_sql(sample, SourceFormat("xl" + "sx"))
    assert f"read_parquet('{pos}')" == build_read_sql(sample, SourceFormat("par" + "quet"))

    wrapped_err = RuntimeError("outer")
    wrapped_err.__cause__ = ValueError("could not convert cell")
    assert ing_fmt._is_xlsx_cell_error(wrapped_err) is True

    csv_f = tmp_path / "d.csv"
    csv_f.write_text("id,name\n1,Ada\n", encoding="utf-8")
    con = duckdb.connect(":memory:")
    try:
        ensure_excel_extension(con)
        spy_csv = MagicMock(wraps=con)
        spy_csv.execute.side_effect = duckdb.InvalidInputException("could not convert")
        with pytest.raises(CorruptedFileError):
            inspect_source(spy_csv, csv_f)
        assert spy_csv.execute.call_count == 1

        two_sheet = tmp_path / "two_sheets.xlsx"
        _make_xlsx_with_workbook_xml(
            two_sheet,
            b'<workbook><sheets><sheet name="First" sheetId="1"/><sheet name="Second" sheetId="2"/></sheets></workbook>',
        )
        orig_exec = con.execute

        def _fail_non_cell_xlsx(sql: str, *args: Any, **kwargs: Any) -> Any:
            if sql.startswith("DESCRIBE FROM"):
                raise duckdb.InvalidInputException("bad archive structure")
            return orig_exec(sql, *args, **kwargs)

        spy_xlsx = MagicMock(wraps=con)
        spy_xlsx.execute.side_effect = _fail_non_cell_xlsx
        with pytest.raises(CorruptedFileError, match="bad archive structure"):
            inspect_source(spy_xlsx, two_sheet)
        assert sum("DESCRIBE FROM" in str(c.args[0]) for c in spy_xlsx.execute.call_args_list) == 1

        seen_sql: list[str] = []

        def _cell_err_then_ok(sql: str, *args: Any, **kwargs: Any) -> Any:
            seen_sql.append(sql)
            if sql.startswith("DESCRIBE FROM") and "all_varchar=true" not in sql:
                raise duckdb.ConversionException("failed to parse cell")
            if sql.startswith("DESCRIBE FROM"):
                return SimpleNamespace(fetchall=lambda: [("id", "VARCHAR")])
            return orig_exec(sql, *args, **kwargs)

        spy_ok = MagicMock(wraps=con)
        spy_ok.execute.side_effect = _cell_err_then_ok
        _, cols, sel_sheet, _, _ = inspect_source(spy_ok, two_sheet)
        assert (cols, sel_sheet) == (["id"], "First")
        assert any("sheet='First'" in s and "all_varchar=true" in s for s in seen_sql)
    finally:
        con.close()


def test_ingest_formats_open_source_sql_and_transcode_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill mutants in inspect_source max_bytes and open_source_sql encoding/BOM/non-utf8 guards."""
    csv_f = tmp_path / "d2.csv"
    csv_f.write_text("id,name\n1,Ada\n", encoding="utf-8")
    bom_f = tmp_path / "bom_only.csv"
    bom_f.write_bytes(b"\xef\xbb\xbfid\n1\n")
    con = duckdb.connect(":memory:")
    try:
        with patch("fused_engine.ingest.encoding.maybe_transcode_csv", wraps=maybe_transcode_csv) as spy_tr:
            inspect_source(con, csv_f)
            assert spy_tr.call_args.kwargs["max_bytes"] == 262_144

        with (
            patch(
                "fused_engine.ingest.formats.inspect_source",
                side_effect=CorruptedFileError("invalid unicode byte sequence"),
            ) as spy_insp,
            monkeypatch.context() as mp,
        ):
            mp.setattr("fused_engine.ingest.encoding.sniff_csv_charset", lambda _p: "latin-1")
            with pytest.raises(CorruptedFileError, match="invalid unicode"), open_source_sql(con, csv_f):
                pass
            assert spy_insp.call_count == 1

        with (
            patch(
                "fused_engine.ingest.formats.inspect_source", side_effect=CorruptedFileError("column mismatch")
            ) as spy_nonu8,
            pytest.raises(CorruptedFileError, match="column mismatch"),
            open_source_sql(con, csv_f),
        ):
            pass
        assert spy_nonu8.call_count == 1

        with (
            patch("fused_engine.ingest.encoding.sniff_csv_charset", return_value="utf-8"),
            patch(
                "fused_engine.ingest.formats.inspect_source", side_effect=CorruptedFileError("invalid unicode")
            ) as spy_bom,
            pytest.raises(CorruptedFileError, match="invalid unicode"),
            open_source_sql(con, bom_f),
        ):
            pass
        assert spy_bom.call_count == 1
    finally:
        con.close()


def test_ingest_encoding_bom_and_chunk_boundaries(tmp_path: Path) -> None:
    """Kill mutants in encoding.py for BOM checks, UTF-8 prefix checks, and 1 MiB chunk sizing."""
    import fused_engine.ingest.encoding as ing_enc

    bom_3 = tmp_path / "bom3.bin"
    bom_3.write_bytes(b"\xef\xbb\xbf")
    bom_4 = tmp_path / "bom4.bin"
    bom_4.write_bytes(b"\xef\xbb\xbfA")
    no_bom = tmp_path / "nobom.bin"
    no_bom.write_bytes(b"ABC")
    assert ing_enc._has_utf8_bom(bom_3) is True
    assert ing_enc._has_utf8_bom(bom_4) is True
    assert ing_enc._has_utf8_bom(no_bom) is False
    assert ing_enc._has_utf8_bom(tmp_path / "missing_bom.bin") is False

    cause_err = RuntimeError("wrapper")
    cause_err.__cause__ = ValueError("invalid unicode byte")
    assert ing_enc._is_utf8_byte_error(cause_err) is True
    assert ing_enc._decode_utf8_prefix(b"ok") is True
    assert ing_enc._decode_utf8_prefix(b"\xc3") is True
    assert ing_enc._decode_utf8_prefix(b"\xc3\x28") is False

    big_u8 = tmp_path / "over_1mib.csv"
    payload = b"a\n" * 524_289
    big_u8.write_bytes(payload)
    dst_full = tmp_path / "over_1mib.out"
    cancel_calls = 0

    def _count_cancel() -> None:
        nonlocal cancel_calls
        cancel_calls += 1

    _transcode_utf16be_to_utf8(big_u8, dst_full, max_bytes=None, encoding="utf-8", check_cancelled=_count_cancel)
    assert cancel_calls == 2
    assert dst_full.stat().st_size == len(payload)


def test_ingest_encoding_exact_limit_bom_chunk2_and_temp_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill remaining encoding.py mutants for max_bytes exact limit, chunk-2 BOM preservation, and NamedTemporaryFile."""
    import fused_engine.ingest.encoding as ing_enc

    payload = b"a\n" * 524_289
    big_u8 = tmp_path / "over_1mib_eq.csv"
    big_u8.write_bytes(payload)
    dst_eq = tmp_path / "over_1mib_eq.out"
    cancel_eq = 0

    def _count_cancel_eq() -> None:
        nonlocal cancel_eq
        cancel_eq += 1

    _transcode_utf16be_to_utf8(
        big_u8, dst_eq, max_bytes=len(payload), encoding="utf-8", check_cancelled=_count_cancel_eq
    )
    assert cancel_eq == 2
    assert dst_eq.stat().st_size == len(payload)

    chunk2_bom = tmp_path / "chunk2_bom.bin"
    chunk2_bom.write_bytes(b"a" * (1 << 20) + "\ufeffb".encode())
    dst_c2 = tmp_path / "chunk2_bom.out"
    _transcode_utf16be_to_utf8(chunk2_bom, dst_c2, max_bytes=None, encoding="utf-8")
    assert dst_c2.read_text(encoding="utf-8") == ("a" * (1 << 20)) + "\ufeffb"

    u16_src = tmp_path / "u16_exists.csv"
    u16_src.write_bytes(b"\xfe\xff" + "id\n1\n".encode("utf-16-be"))
    seen_exists: list[bool] = []
    orig_trans = ing_enc._transcode_utf16be_to_utf8

    def _check_exists_before_write(
        src: Path, dst: Path, max_bytes: int | None = None, *, encoding: str = "utf-16-be", check_cancelled: Any = None
    ) -> None:
        seen_exists.append(dst.exists())
        orig_trans(src, dst, max_bytes=max_bytes, encoding=encoding, check_cancelled=check_cancelled)

    monkeypatch.setattr(ing_enc, "_transcode_utf16be_to_utf8", _check_exists_before_write)
    _, _, tmp_created = maybe_transcode_csv(u16_src, SourceFormat.CSV, "utf-16be", temp_dir=tmp_path)
    assert seen_exists == [True]
    if tmp_created is not None:
        tmp_created.unlink(missing_ok=True)


def test_ingest_views_paths_uid_truth_and_caches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Kill surviving mutants in views.py for path resolution, uid/truth checks, and cache invalidation."""
    import fused_engine.ingest.views as ing_views

    assert ing_views._to_project_rel_posix(SimpleNamespace(project_dir=tmp_path), tmp_path / "a.csv").endswith("a.csv")
    rel_disk = ing_views.get_effective_sources_dir(SimpleNamespace(in_memory=False, sources_dir=Path("z_rel_sources")))
    assert rel_disk == Path("z_rel_sources")
    if rel_disk.exists():
        rel_disk.rmdir()

    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    tilde_csv = tmp_path / "tilde_ing.csv"
    tilde_csv.write_text("id,name\n1,Ada\n", encoding="utf-8")
    assert ing_views._resolve_ingest_source_path("s", "~/tilde_ing.csv") == tilde_csv.resolve()
    assert resolve_unique_id_col("ID", ["ID", "name"]) == "ID"

    with duckdb.connect(":memory:") as con:
        con.execute(
            'CREATE TABLE t_uid10 ("ID" INT); INSERT INTO t_uid10 VALUES (1),(1),(1),(1),(2),(NULL),(NULL),(NULL),(NULL),(NULL);'
        )
        with pytest.raises(FuseProblemError) as exc_uid:
            validate_unique_id_column(con, "t_uid10", "ID")
        assert "5 NULL and 3 duplicate values across 10 rows" in exc_uid.value.detail

    assert ing_views._resolve_truth_col("Truth", {}, ["id", "Truth"]) == "Truth"
    with pytest.raises(ValueError, match="missing"):
        ing_views._resolve_truth_col("Truth", {}, ["id"])

    with ProjectStore(tmp_path / "p_views_edge") as st:
        st.initialize_layout("ViewsEdge")
        pq.write_table(pa.table({"id": [1]}), st.sources_dir / "alpha.parquet")
        assert resolve_target_source(SimpleNamespace(), "default", cfg={"sources": []}) == "default"
        assert resolve_target_source(st, "default", cfg={"sources": [{"name": "a"}, {"name": "b"}]}) == "default"
        assert resolve_target_source(st, "default", cfg={"sources": []}) == "alpha"
        assert (
            resolve_target_source(
                SimpleNamespace(in_memory=True, project_dir=st.project_dir), "default", cfg={"sources": []}
            )
            == "default"
        )

        norm_pq = st.cache_dir / "norm_alpha.parquet"
        norm_pq.write_bytes(b"keep")
        invalidate_source_caches(SimpleNamespace(cache_dir=st.cache_dir), st.get_duckdb_connection(), "alpha")
        assert norm_pq.exists()

        spy_cur = MagicMock(wraps=st.get_duckdb_cursor())
        monkeypatch.setattr(st, "get_duckdb_cursor", lambda: spy_cur)
        register_source_view(st, "alpha", st.sources_dir / "alpha.parquet")
        spy_cur.close.assert_called()
        assert not norm_pq.exists()


def test_ingest_preview_paths_types_and_bounds(tmp_path: Path) -> None:
    """Kill surviving mutants in preview.py for catalog paths, types, 300-row limit, and empty-column guards."""
    import fused_engine.ingest.preview as ing_prev

    assert ing_prev._resolve_catalog_file_path(SimpleNamespace(), "rel.csv") == Path("rel.csv")
    assert ing_prev._resolve_catalog_file_path(SimpleNamespace(in_memory=True), "rel.csv") == Path("rel.csv")

    with ProjectStore(tmp_path / "p_prev_edge") as st:
        st.initialize_layout("PrevEdge")
        csv_305 = tmp_path / "rows_305.csv"
        csv_305.write_text("id,name\n" + "".join(f"{i},n{i}\n" for i in range(305)), encoding="utf-8")
        pv_300 = get_source_preview(st, file_path=csv_305, limit=300, offset=0)
        assert pv_300.types == {"id": "BIGINT", "name": "VARCHAR"}
        assert pv_300.total_rows == 305

        csv_5 = tmp_path / "rows_5.csv"
        csv_5.write_text("id,name\n1,a\n2,b\n3,c\n4,d\n5,e\n", encoding="utf-8")
        with patch.object(ing_prev, "open_source_sql", wraps=open_source_sql) as spy_open:
            pv_5 = get_source_preview(st, file_path=csv_5, limit=10, offset=0)
            assert spy_open.call_args.kwargs["max_bytes"] == 4 * 1024 * 1024
        assert pv_5.total_rows == 5

        with patch("fused_engine.ingest.preview._fetch_preview_rows", return_value=([], {}, [])):
            con0 = st.get_duckdb_connection()
            con0.execute("CREATE OR REPLACE VIEW src_empty_cols AS SELECT 1 AS id")
            pv_emp = get_source_preview(st, "empty_cols")
            assert pv_emp.total_rows == 0


def _write_two_sheet_xlsx(path: Path) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            '<Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>',
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        )
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
            '<sheet name="FirstSheet" sheetId="1" r:id="rId1"/><sheet name="SecondSheet" sheetId="2" r:id="rId2"/></sheets></workbook>',
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/></Relationships>',
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            '<row r="1"><c r="A1" t="inlineStr"><is><t>col1</t></is></c></row>'
            '<row r="2"><c r="A2" t="inlineStr"><is><t>from_first</t></is></c></row></sheetData></worksheet>',
        )
        zf.writestr(
            "xl/worksheets/sheet2.xml",
            '<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            '<row r="1"><c r="A1" t="inlineStr"><is><t>col2</t></is></c></row>'
            '<row r="2"><c r="A2" t="inlineStr"><is><t>from_second</t></is></c></row></sheetData></worksheet>',
        )


def test_ingest_preview_xlsx_multisheet_and_non_utf8_guards(tmp_path: Path) -> None:
    """Kill mutants in preview.py for multi-sheet XLSX selection and non-utf8 fallback guards."""
    import fused_engine.ingest.preview as ing_prev

    two_sh_xlsx = tmp_path / "two_vis.xlsx"
    _write_two_sheet_xlsx(two_sh_xlsx)

    with ProjectStore(tmp_path / "p_prev_xlsx") as st:
        st.initialize_layout("PrevXLSX")
        st.write_config({**st.read_config(), "sources": [{"name": "unm_two", "file_path": str(two_sh_xlsx)}]})
        ref_two = _resolve_preview_ref(st, st.get_duckdb_connection(), "unm_two")
        assert ref_two is not None
        assert "FirstSheet" in ref_two

        with (
            patch.object(ing_prev, "_fetch_preview_rows", side_effect=duckdb.Error("bad xlsx body")) as spy_fp,
            pytest.raises(duckdb.Error, match="bad xlsx body"),
        ):
            get_source_preview(st, file_path=two_sh_xlsx, limit=5)
        assert spy_fp.call_count == 1

        with (
            patch.object(
                ing_prev,
                "_fetch_preview_rows",
                side_effect=[
                    duckdb.ConversionException("failed to parse cell"),
                    (["col1"], {"col1": "VARCHAR"}, [{"col1": "from_first"}]),
                ],
            ),
            patch.object(ing_prev, "build_read_sql", wraps=build_read_sql) as spy_brs,
        ):
            pv_first = get_source_preview(st, file_path=two_sh_xlsx, limit=5)
        assert pv_first.rows == [{"col1": "from_first"}]
        assert spy_brs.call_args.kwargs["sheet"] == "FirstSheet"

        csv_plain = tmp_path / "plain_enc.csv"
        csv_plain.write_text("id,name\n1,Ada\n", encoding="utf-8")
        with (
            patch.object(ing_prev, "_preview_file_once", side_effect=duckdb.Error("invalid unicode")) as spy_pfo,
            pytest.raises(duckdb.Error, match="invalid unicode"),
        ):
            get_source_preview(st, file_path=csv_plain, encoding="utf-8")
        assert spy_pfo.call_count == 1


def test_ingest_pipeline_timings_catalog_and_steps(tmp_path: Path) -> None:
    """Kill pipeline.py mutants for monotonic naming, duration_ms, __row omission, catalog indices, and _step_done."""
    from sqlalchemy import select

    import fused_engine.ingest.pipeline as ing_pipe
    from fused_engine.storage.models import JobCheckpoint

    two_sh_xlsx = tmp_path / "two_vis_pipe.xlsx"
    _write_two_sheet_xlsx(two_sh_xlsx)

    with ProjectStore(tmp_path / "p_pipe_extra") as st:
        st.initialize_layout("PipeExtra")
        snap_src = tmp_path / "snap_m.parquet"
        snap_src.write_bytes(b"pq")
        with patch("time.monotonic", return_value=1.234):
            bak = _snapshot_existing_parquet(snap_src, tmp_path, "snap")
        assert bak.name == ".snap_1234.parquet.bak"
        bak.unlink()

        spy_con = MagicMock(wraps=st.get_duckdb_connection())
        with patch("time.monotonic", return_value=22.345678):
            ing_pipe._copy_xlsx_to_parquet(spy_con, two_sh_xlsx, "FirstSheet", ["col1"], tmp_path / "out_stg.parquet")
        assert any("__xlsx_stg_2345678" in str(c.args[0]) for c in spy_con.execute.call_args_list if c.args)
        assert "__row" not in pq.read_schema(tmp_path / "out_stg.parquet").names

        alpha_csv = tmp_path / "alpha.csv"
        alpha_csv.write_text("Alpha,beta\n1,a\n2,b\n", encoding="utf-8")
        zebra_csv = tmp_path / "zebra.csv"
        zebra_csv.write_text("Alpha,beta\n10,z\n", encoding="utf-8")
        pipe = IngestPipeline(st)
        pipe.ingest_source("zebra", zebra_csv, unique_id_col="Alpha")
        pipe.ingest_source("alpha", alpha_csv, unique_id_col="Alpha")
        st.mark_stage_done("normalize")
        with st.get_sqlite_session() as s:
            s.add(Job(id="j_time", kind="import", status="running"))
            s.commit()
        ctx_t = JobContext("j_time", "import", {}, st, threading.Event())
        ticks = iter([10.0, 10.5, 21.5, 21.5, 21.5, 21.5])
        with patch("fused_engine.ingest.pipeline.time", SimpleNamespace(monotonic=lambda: next(ticks))):
            res_a = pipe.ingest_source("alpha", alpha_csv, unique_id_col="Alpha", job_ctx=ctx_t)
        assert res_a.duration_ms == 11500
        assert st.get_stage_state()["normalize"]["status"] == "stale"
        srcs = st.read_config()["sources"]
        assert [s["name"] for s in srcs] == ["zebra", "alpha"]
        assert srcs[1]["columns"] == ["Alpha", "beta"]
        with st.get_sqlite_session() as s:
            cps = {
                (cp.step, cp.chunk_key): (cp.output_path, cp.duration_ms)
                for cp in s.scalars(select(JobCheckpoint).where(JobCheckpoint.job_id == "j_time")).all()
            }
        assert cps[("register", "alpha")] == ("project.sqlite", 11500)

        check_spy = MagicMock(side_effect=JobCancelledException("cancelled"))
        ctx_s = SimpleNamespace(
            record_checkpoint=lambda *_a: None, report_progress=lambda **_kw: None, check_cancelled=check_spy
        )
        with pytest.raises(JobCancelledException):
            ing_pipe._step_done(ctx_s, "synthesize_view", "alpha", "src_alpha", 2, 0.0, 2)
        assert check_spy.call_count == 1
        check_spy.reset_mock()
        ing_pipe._step_done(ctx_s, "register", "alpha", "project.sqlite", 2, 0.0, 3)
        check_spy.assert_not_called()


def test_ingest_pipeline_parallel_retry_and_preserve_order(tmp_path: Path) -> None:
    """Kill pipeline.py mutants in _copy_tabular_to_parquet and _preserve_insertion_order."""
    import fused_engine.ingest.pipeline as ing_pipe

    con = duckdb.connect(":memory:")
    try:
        csv_f = tmp_path / "tab.csv"
        csv_f.write_text("id,val\n1,a\n", encoding="utf-8")
        out_pq = tmp_path / "tab.parquet"

        class _WeakObj:
            pass

        k1, k2 = _WeakObj(), _WeakObj()
        with ing_pipe._preserve_insertion_order(con, scope_key=k1):
            assert k1 in ing_pipe._PRESERVE_ORDER_WEAK_REFS
            with (
                ing_pipe._preserve_insertion_order(con, scope_key=k1),
                ing_pipe._preserve_insertion_order(con, scope_key=k1),
            ):
                assert ing_pipe._PRESERVE_ORDER_WEAK_REFS[k1] == 3
            with ing_pipe._preserve_insertion_order(con, scope_key=k2):
                assert ing_pipe._PRESERVE_ORDER_WEAK_REFS[k2] == 1
        assert k1 not in ing_pipe._PRESERVE_ORDER_WEAK_REFS

        with ing_pipe._preserve_insertion_order(con, scope_key=k1):
            ing_pipe._PRESERVE_ORDER_WEAK_REFS.clear()

        seen_parallel: list[str] = []
        orig_exec = con.execute

        def _fail_quoted_newline(sql: str, *args: Any, **kwargs: Any) -> Any:
            if "DESCRIBE FROM" in sql:
                seen_parallel.append(sql)
                if "parallel=true" in sql:
                    raise duckdb.InvalidInputException("quoted value has newline")
            return orig_exec(sql, *args, **kwargs)

        proxy_par = MagicMock(wraps=con)
        proxy_par.execute.side_effect = _fail_quoted_newline
        ing_pipe._copy_tabular_to_parquet(proxy_par, csv_f, SourceFormat.CSV, None, ",", "utf-8", ["id", "val"], out_pq)
        assert len(seen_parallel) == 2
        assert "parallel=true" in seen_parallel[0]
        assert "parallel=false" in seen_parallel[1]

        ev_can = threading.Event()
        ev_can.set()
        ctx_can = SimpleNamespace(is_cancelled=ev_can.is_set)
        for err_msg in ("parallel new lines", "parallel error only", "newline error only"):
            proxy_err = MagicMock(wraps=con)
            proxy_err.execute.side_effect = duckdb.InvalidInputException(err_msg)
            with pytest.raises(duckdb.InvalidInputException):
                ing_pipe._copy_tabular_to_parquet(
                    proxy_err, csv_f, SourceFormat.CSV, None, ",", "utf-8", ["id", "val"], out_pq, job_ctx=ctx_can
                )
        proxy_int = MagicMock(wraps=con)
        proxy_int.execute.side_effect = duckdb.InterruptException("user interrupt")
        with pytest.raises(duckdb.InterruptException):
            ing_pipe._copy_tabular_to_parquet(
                proxy_int, csv_f, SourceFormat.CSV, None, ",", "utf-8", ["id", "val"], out_pq
            )
        proxy_frn = MagicMock(wraps=con)
        proxy_frn.execute.side_effect = duckdb.InvalidInputException("parallel new lines")
        with pytest.raises(duckdb.InvalidInputException):
            ing_pipe._copy_tabular_to_parquet(
                proxy_frn, csv_f, SourceFormat.CSV, None, ",", "utf-8", ["file_row_number", "val"], out_pq
            )
        assert proxy_frn.execute.call_count == 1
    finally:
        con.close()


def test_ingest_pipeline_convert_errors_and_mem_rollback(tmp_path: Path) -> None:
    """Kill pipeline.py mutants in _convert_once, _convert_to_parquet, in-memory checkpoint, and rollback."""
    from sqlalchemy import select

    import fused_engine.ingest.pipeline as ing_pipe
    from fused_engine.storage.models import JobCheckpoint

    with ProjectStore(":memory:", in_memory=True) as mem_st:
        mem_st.initialize_layout("MemPipe")
        pipe = IngestPipeline(mem_st)
        csv_m = tmp_path / "mem.csv"
        csv_m.write_text("id,name\n1,Ada\n", encoding="utf-8")
        with (
            patch.object(ing_pipe, "_copy_tabular_to_parquet", side_effect=duckdb.InterruptException("stop")),
            pytest.raises(duckdb.InterruptException),
        ):
            pipe._convert_once(mem_st.get_duckdb_connection(), csv_m, "utf-8", tmp_path / "m.parquet")

        with (
            patch.object(ing_pipe, "_copy_tabular_to_parquet", side_effect=duckdb.Error("bad syntax")),
            pytest.raises(CorruptedFileError),
        ):
            pipe._convert_once(mem_st.get_duckdb_connection(), csv_m, "utf-8", tmp_path / "m.parquet")

        ev_c2 = threading.Event()
        ev_c2.set()
        ctx_c2 = SimpleNamespace(is_cancelled=ev_c2.is_set)
        with (
            patch.object(ing_pipe, "_copy_tabular_to_parquet", side_effect=duckdb.Error("other")),
            pytest.raises(duckdb.Error),
        ):
            pipe._convert_once(mem_st.get_duckdb_connection(), csv_m, "utf-8", tmp_path / "m.parquet", job_ctx=ctx_c2)

        with (
            patch.object(ing_pipe, "sniff_csv_charset", return_value="latin-1"),
            patch.object(pipe, "_convert_once", side_effect=CorruptedFileError("invalid unicode")) as spy_co,
            pytest.raises(CorruptedFileError),
        ):
            pipe._convert_to_parquet(csv_m, tmp_path / "m2.parquet")
        assert spy_co.call_count == 1

        with mem_st.get_sqlite_session() as sess:
            sess.add(Job(id="j_mem", kind="import", status="running"))
            sess.commit()
        ctx_mem = JobContext("j_mem", "import", {}, mem_st, threading.Event())
        res_mem = pipe.ingest_source("mem_src", csv_m, unique_id_col="id", job_ctx=ctx_mem)
        with mem_st.get_sqlite_session() as sess:
            reg_cp = sess.scalars(
                select(JobCheckpoint).where(JobCheckpoint.job_id == "j_mem", JobCheckpoint.step == "register")
            ).one()
            assert reg_cp.output_path == str(res_mem.parquet_path).replace("\\", "/")

        with (
            patch.object(su, "replace_atomic", side_effect=OSError("atomic fail")) as spy_rep,
            pytest.raises(OSError, match="atomic fail"),
        ):
            pipe.ingest_source("mem_src", csv_m, unique_id_col="id")
        assert spy_rep.call_count == 1


def test_ingest_pipeline_mutation_kills(tmp_path: Path) -> None:
    """Kill remaining pipeline.py mutants in _step_done, _rollback_ingest, _preserve_insertion_order, and convert."""
    import fused_engine.ingest.pipeline as ing_pipe

    seen_eta: list[int | None] = []
    ctx_eta = SimpleNamespace(
        record_checkpoint=lambda *_a: None,
        report_progress=lambda **kw: seen_eta.append(kw["eta_s"]),
        check_cancelled=lambda: None,
    )
    ing_pipe._step_done(ctx_eta, "extra", "k", "out", 1, 0.0, 4)
    assert seen_eta == [None]

    with ProjectStore(":memory:", in_memory=True) as st:
        st.initialize_layout("PipeKills")
        pipe = IngestPipeline(st)
        missing_pq = tmp_path / "missing.parquet"
        ing_pipe._rollback_ingest(
            store=st, source_name="s1", target_pq=missing_pq, backup_pq=None, existed=False, replaced=False
        )
        pipe._catalog_source("s1", tmp_path / "s1.csv", missing_pq, "id", 0, ["id"], {"id": "BIGINT"})
        assert st.read_config()["sources"][0]["file_size_bytes"] == 0

        class _WeakKey:
            pass

        con = st.get_duckdb_connection()
        k1 = _WeakKey()
        with ing_pipe._preserve_insertion_order(con, scope_key=k1):
            with ing_pipe._preserve_insertion_order(con, scope_key=k1):
                with ing_pipe._preserve_insertion_order(con, scope_key=k1):
                    assert ing_pipe._PRESERVE_ORDER_WEAK_REFS[k1] == 3
                assert ing_pipe._PRESERVE_ORDER_WEAK_REFS[k1] == 2
            assert ing_pipe._PRESERVE_ORDER_WEAK_REFS[k1] == 1


def test_ingest_pipeline_copy_and_convert_kills(tmp_path: Path) -> None:
    """Kill remaining pipeline.py mutants in _copy_tabular_to_parquet and _convert_to_parquet."""
    import fused_engine.ingest.pipeline as ing_pipe

    with ProjectStore(":memory:", in_memory=True) as st:
        st.initialize_layout("PipeCopyKills")
        pipe = IngestPipeline(st)
        con = st.get_duckdb_connection()

        csv_2col = tmp_path / "two.csv"
        csv_2col.write_text("id,val\n1,a\n", encoding="utf-8")
        out_pq = tmp_path / "two.parquet"
        seen_sql: list[str] = []
        orig_exec = con.execute

        def _cap_exec(sql: str, *args: Any, **kwargs: Any) -> Any:
            seen_sql.append(sql)
            return orig_exec(sql, *args, **kwargs)

        proxy = MagicMock(wraps=con)
        proxy.execute.side_effect = _cap_exec
        ing_pipe._copy_tabular_to_parquet(
            proxy, csv_2col, SourceFormat.CSV, None, ",", "utf-8", ["file_row_number", "val"], out_pq
        )
        assert any("parallel=false" in s for s in seen_sql)

        ing_pipe._copy_tabular_to_parquet(con, csv_2col, SourceFormat.CSV, None, ",", "utf-8", ["id"], out_pq)
        assert pq.read_table(str(out_pq)).column_names == ["id"]

        proxy_nl = MagicMock(wraps=con)
        proxy_nl.execute.side_effect = duckdb.InvalidInputException("newline error only")
        with pytest.raises(duckdb.InvalidInputException):
            ing_pipe._copy_tabular_to_parquet(proxy_nl, csv_2col, SourceFormat.CSV, None, ",", "utf-8", ["id"], out_pq)
        assert proxy_nl.execute.call_count == 1

        z_src = tmp_path / "z_src.csv"
        z_src.write_bytes("id,val\n1,a\n".encode("utf-16-be"))
        a_out = tmp_path / "a_out.parquet"
        pipe._convert_to_parquet(z_src, a_out)
        assert a_out.exists()
        assert not (tmp_path / "a_out.utf8.csv").exists()

        u8_src = tmp_path / "u8.csv"
        u8_src.write_text("id,val\n1,a\n", encoding="utf-8")
        for enc, msg in (("windows-1252", "invalid unicode"), ("utf-8", "other syntax error")):
            with (
                patch.object(ing_pipe, "sniff_csv_charset", return_value=enc),
                patch.object(pipe, "_convert_once", side_effect=CorruptedFileError(msg)) as spy_co,
                pytest.raises(CorruptedFileError),
            ):
                pipe._convert_to_parquet(u8_src, tmp_path / "fail.parquet")
            assert spy_co.call_count == 1


def test_ingest_preview_mutation_kills(tmp_path: Path) -> None:
    """Kill remaining preview.py mutants in _resolve_preview_ref and _preview_file_once."""
    import fused_engine.ingest.preview as ing_prev

    with ProjectStore(tmp_path / "proj") as st:
        st.initialize_layout("PrevKills")
        raw_csv = tmp_path / "raw.csv"
        raw_csv.write_text("id,name\n1,Ada\n2,Bob\n", encoding="utf-8")
        st.update_config(lambda c: c.update({"sources": [{"name": "raw_csv", "file_path": str(raw_csv)}]}))
        temps: list[Path] = []
        cur = st.get_duckdb_cursor()
        try:
            with (
                patch.object(ing_prev, "ensure_excel_extension") as spy_xlsx,
                patch.object(ing_prev, "maybe_transcode_csv", return_value=(raw_csv, "utf-8", None)) as spy_mt,
            ):
                ref = _resolve_preview_ref(store=st, cur=cur, source_name="raw_csv", temp_files=temps)
            assert ref is not None
            spy_xlsx.assert_not_called()
            assert spy_mt.call_args.kwargs["max_bytes"] == 4 * 1024 * 1024
        finally:
            cur.close()

        pq_file = tmp_path / "two.parquet"
        pq.write_table(pa.table({"id": [1, 2], "name": ["Ada", "Bob"]}), str(pq_file))
        for fpath, expect_count in ((raw_csv, False), (pq_file, True)):
            sql_log: list[str] = []
            real_cur = st.get_duckdb_cursor()
            orig_exec = real_cur.execute

            def _log_exec(sql: str, *args: Any, _orig: Any = orig_exec, _log: list[str] = sql_log, **kw: Any) -> Any:
                _log.append(sql)
                return _orig(sql, *args, **kw)

            proxy_cur = MagicMock(wraps=real_cur)
            proxy_cur.execute.side_effect = _log_exec
            try:
                with patch.object(st, "get_duckdb_cursor", return_value=proxy_cur):
                    pv = get_source_preview(st, limit=10, offset=0, file_path=fpath)
                assert pv.total_rows == 2
                has_count = any("SELECT COUNT(*)" in s for s in sql_log)
                assert has_count is expect_count
            finally:
                real_cur.close()


def test_ingest_views_formats_encoding_mutation_kills(tmp_path: Path) -> None:
    """Kill remaining mutants in views.py, formats.py, and encoding.py."""
    import fused_engine.ingest.formats as ing_fmt
    import fused_engine.ingest.views as ing_views

    with ProjectStore(tmp_path / "disk_proj") as st:
        st.initialize_layout("DiskViews")
        assert ing_views._to_project_rel_posix(st, st.sources_dir / "a.parquet") == "sources/a.parquet"
        assert resolve_target_source(store=st, source_name="default", cfg={}) == "default"

        con = st.get_duckdb_connection()
        con.execute("CREATE TABLE null_uid AS SELECT CAST(NULL AS BIGINT) AS id")
        with pytest.raises(FuseProblemError) as exc_uid:
            validate_unique_id_column(con, "null_uid", "id")
        assert "1 NULL and 0 duplicate values across 1 rows" in exc_uid.value.detail

        non_interned = "".join(["__", "none", "__"])
        assert ing_views._resolve_truth_col(non_interned, {}, ["id"]) == "__none__"

        cause = RuntimeError("root_cause")
        with pytest.raises(FuseProblemError) as exc_prob:
            ing_fmt._prob("BAD_CODE", "bad detail", "fix it", exc=cause)
        assert exc_prob.value.__cause__ is cause

        csv_f = tmp_path / "enc.csv"
        csv_f.write_text("id,val\n1,a\n", encoding="utf-8")
        assert maybe_transcode_csv(path=csv_f, fmt=SourceFormat.CSV, enc="utf-8") == (csv_f, "utf-8", None)

        with (
            patch("fused_engine.ingest.encoding.sniff_csv_charset", return_value="windows-1252"),
            patch.object(ing_fmt, "inspect_source", side_effect=CorruptedFileError("invalid unicode")) as spy_ins,
            pytest.raises(CorruptedFileError),
            open_source_sql(con, csv_f),
        ):
            pass
        assert spy_ins.call_count == 1


def test_ingest_csv_retries_full_type_scan_when_late_value_breaks_sniffed_type(tmp_path: Path) -> None:
    """A column that looks numeric for the whole 20,480-row sniff sample but holds text later must still ingest."""
    rows = [f"{i},{i % 7}" for i in range(1, 20_601)]
    rows[-1] = "20600,Yes"
    csv_f = tmp_path / "late_text.csv"
    csv_f.write_text("id,tel_local\n" + "\n".join(rows) + "\n", encoding="utf-8")

    with ProjectStore(tmp_path / "p_late") as st:
        st.initialize_layout("Late Text")
        res = IngestPipeline(st).ingest_source("late", csv_f, unique_id_col="id")

        last = (
            st.get_duckdb_connection()
            .execute(f"SELECT tel_local FROM read_parquet({su.sql_str(str(res.parquet_path))}) WHERE id = 20600")
            .fetchone()
        )
    assert res.row_count == 20_600
    assert last == ("Yes",)
