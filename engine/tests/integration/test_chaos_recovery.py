"""OS-level subprocess SIGKILL chaos recovery & hostile dataset fuzzing integration tests (0.9-03)."""

from __future__ import annotations

import html
import io
import sqlite3
import subprocess
import sys
import threading
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pyarrow.parquet as pq
import pytest
import splink.comparison_library as cl

from fused_engine import export, ingest, profile
from fused_engine.cluster.runner import match_incremental_subgraph, run_cluster_job
from fused_engine.jobs.manager import boot_recover, job_manager
from fused_engine.normalize import preview_macro_transformations
from fused_engine.predict import run_predict_job
from fused_engine.schemas import MacroDefinition, MacroStep
from fused_engine.storage.models import Job, ModelVersion
from fused_engine.storage.store import ProjectStore
from fused_engine.training import run_training_job

from .conftest import wait_for_job

if TYPE_CHECKING:
    from collections.abc import Callable

    from fused_engine.jobs.context import JobContext

pytestmark = pytest.mark.integration

_CHAOS_CHILD_SCRIPT = r"""
import sys
import threading
from pathlib import Path
from fused_engine import sqlutil as su
from fused_engine.cluster.runner import match_incremental_subgraph, run_cluster_job
from fused_engine.export import run_export_job
from fused_engine.ingest import run_ingest_job
from fused_engine.jobs.manager import JobManager
from fused_engine.predict import run_predict_job
from fused_engine.storage.store import ProjectStore
from fused_engine.training import run_training_job

stage, proj_dir_s, extra = sys.argv[1], sys.argv[2], sys.argv[3]
proj_dir = Path(proj_dir_s)
stage_dirs = {"sources", "models", "pairs", "cache", "exports"}
orig_replace = su.replace_atomic
job_id_holder = [""]
armed = threading.Event()
signalled = threading.Event()

def _is_stage_temp(src_p: Path, dst_p: Path) -> bool:
    name = src_p.name
    if not (name.endswith((".tmp", ".part")) or ".tmp_" in name):
        return False
    try:
        rel_parts = set(dst_p.resolve().relative_to(proj_dir.resolve()).parts)
    except ValueError:
        return False
    return bool(rel_parts & stage_dirs)

def _barrier_replace(src, dst):
    src_p, dst_p = Path(src), Path(dst)
    if armed.is_set() and not signalled.is_set() and _is_stage_temp(src_p, dst_p):
        if not src_p.is_file():
            raise RuntimeError(f"Expected temp artifact missing before replace: {src_p}")
        signalled.set()
        sys.stdout.write(f"READY|{src_p.resolve()}|{job_id_holder[0]}\n")
        sys.stdout.flush()
        # Block on stdin until parent delivers OS SIGKILL / TerminateProcess.
        sys.stdin.read()
    return orig_replace(src, dst)

store = ProjectStore.open_project(proj_dir, hydrate=True)
jm = JobManager()
su.replace_atomic = _barrier_replace

def _run_inc(ctx):
    cur = ctx.get_duckdb_cursor()
    try:
        match_incremental_subgraph(
            con=cur,
            store=ctx.store,
            new_records=[
                {"unique_id": "201", "candidate_links": [{"target_uid": "1", "match_weight": 4.5}]},
                {"unique_id": "202", "candidate_links": [{"target_uid": "3", "match_weight": 4.2}]},
            ],
            clusters_table="clusters",
            threshold_weight=0.0,
            model_version="v1",
            job_id=ctx.job_id,
        )
    finally:
        cur.close()

runners = {
    "ingest": ("ingest", {"name": "people", "file_path": extra, "unique_id_col": "unique_id"}, run_ingest_job),
    "train": ("train_em", {"kind": "em", "max_pairs": 1000, "seed": 42, "training_rule": "l.surname = r.surname"}, run_training_job),
    "predict": ("predict", {"model_version": "v1", "mode": "full", "num_chunks": 1, "threshold_match_weight": -10.0}, run_predict_job),
    "cluster": ("cluster", {"model_version": "v1", "threshold_match_weight": 0.0}, run_cluster_job),
    "incremental": ("incremental_match", {"model_version": "v1"}, _run_inc),
    "export": ("export", {"destination_path": extra, "format": "csv", "export_type": "clusters", "model_version": "v1"}, run_export_job),
}
kind, params, fn = runners[stage]
done = threading.Event()
err_box = []

def _exec(ctx):
    job_id_holder[0] = ctx.job_id
    armed.set()
    try:
        fn(ctx)
    except BaseException as exc:
        err_box.append(repr(exc))
    finally:
        done.set()

jm.submit_job(store, kind, params, _exec)
done.wait(timeout=30.0)
if err_box:
    sys.stderr.write(f"STAGE_ERROR: {err_box[0]}\n")
    sys.stderr.flush()
sys.exit(2)
"""


def _default_comparisons() -> list[dict[str, Any]]:
    return [
        cast("dict[str, Any]", cast("Any", cl.ExactMatch(c).get_comparison("duckdb")).as_dict())
        for c in ("first_name", "surname", "dob")
    ]


def _write_people_csv(path: Path) -> Path:
    path.write_text(
        "unique_id,first_name,surname,dob\n"
        "1,John,Smith,1980-01-01\n"
        "2,Jon,Smith,1980-01-01\n"
        "3,Jane,Doe,1990-05-15\n"
        "4,Jane,Doe,1990-05-15\n"
        "5,Bob,Johnson,1975-11-20\n"
        "6,Rob,Johnson,1975-11-20\n"
        "7,Alice,Brown,1988-03-10\n"
        "8,David,Wilson,1995-07-25\n",
        encoding="utf-8",
    )
    return path


def _run_and_wait_job(
    store: ProjectStore, kind: str, params: dict[str, Any], runner: Callable[[JobContext], Any]
) -> Job:
    jid = job_manager.submit_job(store, kind, params, runner)
    return wait_for_job(store, jid, timeout=25.0)


def _seed_project_to_stage(stage: str, proj_dir: Path, csv_path: Path) -> None:
    with ProjectStore.open_project(proj_dir) as store:
        if stage == "ingest":
            return
        ingest.IngestPipeline(store).ingest_source("people", csv_path, unique_id_col="unique_id")
        store.write_config(
            {
                **store.read_config(),
                "link_mode": "dedupe_only",
                "blocking": ["l.surname = r.surname"],
                "comparisons": _default_comparisons(),
            }
        )
        if stage == "train":
            return
        tr_params = {"kind": "em", "max_pairs": 1000, "seed": 42, "training_rule": "l.surname = r.surname"}
        assert _run_and_wait_job(store, "train_em", tr_params, run_training_job).status == "done"
        if stage == "predict":
            return
        pr_params = {"model_version": "v1", "mode": "full", "num_chunks": 1, "threshold_match_weight": -10.0}
        assert _run_and_wait_job(store, "predict", pr_params, run_predict_job).status == "done"
        if stage == "cluster":
            return
        cl_params = {"model_version": "v1", "threshold_match_weight": 0.0}
        assert _run_and_wait_job(store, "cluster", cl_params, run_cluster_job).status == "done"


def _read_ready_line(proc: subprocess.Popen[str], timeout: float = 30.0) -> tuple[Path, str]:
    line_box: list[str] = []

    def _reader() -> None:
        if proc.stdout is not None:
            line_box.append(proc.stdout.readline())

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()
    reader.join(timeout=timeout)
    line = line_box[0].strip() if line_box else ""
    if not line.startswith("READY|"):
        stderr_out = proc.stderr.read() if proc.stderr is not None and proc.poll() is not None else ""
        raise AssertionError(
            f"Child did not emit READY signal (line={line!r}, rc={proc.poll()}, stderr={stderr_out!r})"
        )
    _, raw_tmp, job_id = line.split("|", 2)
    return Path(raw_tmp), job_id


def _spawn_and_sigkill_mid_write(stage: str, proj_dir: Path, extra: str = "") -> tuple[Path, str]:
    proc = subprocess.Popen(
        [sys.executable, "-u", "-c", _CHAOS_CHILD_SCRIPT, stage, str(proj_dir), extra],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        tmp_artifact, job_id = _read_ready_line(proc)
        assert tmp_artifact.is_file(), f"Expected in-flight temp artifact on disk: {tmp_artifact}"
        assert job_id, "Expected active Job ID from child subprocess"
        proc.kill()
        proc.wait(timeout=10.0)
        assert proc.poll() is not None
        assert proc.returncode != 0
        return tmp_artifact, job_id
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                pipe.close()


def _assert_sqlite_integrity_ok(proj_dir: Path) -> None:
    con = sqlite3.connect(proj_dir / "project.sqlite")
    try:
        assert con.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    finally:
        con.close()


def _find_orphan_artifacts(proj_dir: Path) -> list[str]:
    return sorted(
        str(p.relative_to(proj_dir))
        for p in proj_dir.rglob("*")
        if p.is_file() and (p.name.endswith((".tmp", ".part")) or ".tmp_" in p.name)
    )


def _reopen_and_recover(proj_dir: Path, job_id: str) -> tuple[ProjectStore, list[str]]:
    store = ProjectStore.open_project(proj_dir, hydrate=False)
    try:
        boot_recover(store)
        with store.get_sqlite_session() as sess:
            rec = sess.get(Job, job_id)
            assert rec is not None
            assert rec.status in ("interrupted", "failed")
            assert rec.finished_at is not None
        orphans = _find_orphan_artifacts(proj_dir)
        store.hydrate_views()
        return store, orphans
    except Exception:
        store.close()
        raise


def _retry_and_verify_stage(stage: str, store: ProjectStore, csv_path: Path, export_name: str) -> None:
    if stage == "ingest":
        params: dict[str, Any] = {"name": "people", "file_path": str(csv_path), "unique_id_col": "unique_id"}
        assert _run_and_wait_job(store, "ingest", params, ingest.run_ingest_job).status == "done"
        assert store.get_duckdb_connection().execute('SELECT COUNT(*) FROM "src_people"').fetchone() == (8,)
        return
    if stage == "train":
        tr_params = {"kind": "em", "max_pairs": 1000, "seed": 42, "training_rule": "l.surname = r.surname"}
        assert _run_and_wait_job(store, "train_em", tr_params, run_training_job).status == "done"
        with store.get_sqlite_session() as sess:
            assert sess.query(ModelVersion).count() >= 1
        assert list(store.models_dir.glob("v*/settings.json"))
        return
    if stage == "predict":
        pr_params = {"model_version": "v1", "mode": "full", "num_chunks": 1, "threshold_match_weight": -10.0}
        assert _run_and_wait_job(store, "predict", pr_params, run_predict_job).status == "done"
        assert list(store.pairs_dir.glob("*/scored/v1/*.parquet"))
        return
    if stage == "cluster":
        cl_params = {"model_version": "v1", "threshold_match_weight": 0.0}
        assert _run_and_wait_job(store, "cluster", cl_params, run_cluster_job).status == "done"
        assert pq.read_metadata(store.cache_dir / "clusters_v1.parquet").num_rows == 8
        return
    if stage == "incremental":

        def _inc_runner(ctx: JobContext) -> None:
            cur = ctx.get_duckdb_cursor()
            try:
                match_incremental_subgraph(
                    con=cur,
                    store=ctx.store,
                    new_records=[{"unique_id": "201", "candidate_links": [{"target_uid": "1", "match_weight": 4.5}]}],
                    clusters_table="clusters",
                    threshold_weight=0.0,
                    model_version="v1",
                    job_id=ctx.job_id,
                )
            finally:
                cur.close()

        assert _run_and_wait_job(store, "incremental_match", {"model_version": "v1"}, _inc_runner).status == "done"
        assert pq.read_metadata(store.cache_dir / "clusters_v1.parquet").num_rows == 9
        return
    exp_params = {"destination_path": export_name, "format": "csv", "export_type": "clusters", "model_version": "v1"}
    assert _run_and_wait_job(store, "export", exp_params, export.run_export_job).status == "done"
    out_csv = store.exports_dir / export_name
    assert out_csv.is_file()
    assert len(out_csv.read_text(encoding="utf-8").splitlines()) == 9


@pytest.mark.parametrize("stage", ["ingest", "train", "predict", "cluster", "incremental", "export"])
def test_subprocess_sigkill_mid_write_recovers_and_retries(stage: str, tmp_path: Path) -> None:
    """Kill a real child subprocess via OS SIGKILL mid-write and assert SQLite, boot_recover, zero orphans, and retry."""
    proj_dir = tmp_path / f"chaos_{stage}"
    csv_path = _write_people_csv(tmp_path / f"people_{stage}.csv")
    export_name = "clusters_recovered.csv"
    _seed_project_to_stage(stage, proj_dir, csv_path)
    extra = str(csv_path) if stage == "ingest" else (export_name if stage == "export" else "")

    _, killed_job_id = _spawn_and_sigkill_mid_write(stage, proj_dir, extra)

    _assert_sqlite_integrity_ok(proj_dir)
    store, orphans_after_recover = _reopen_and_recover(proj_dir, killed_job_id)
    try:
        _retry_and_verify_stage(stage, store, csv_path, export_name)
    finally:
        job_manager.cancel_store_jobs(store)
        store.close()
    assert orphans_after_recover == [], f"Orphan temp/part files survived boot_recover: {orphans_after_recover}"
    assert _find_orphan_artifacts(proj_dir) == []


def _build_xlsx_bytes(rows: list[list[Any]], sheet: str = "Sheet1") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>',
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        )
        zf.writestr(
            "xl/workbook.xml",
            f'<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="{sheet}" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>',
        )
        row_xml = [
            f'<row r="{ri}">'
            + "".join(
                f'<c r="{chr(65 + ci)}{ri}"><v>{v}</v></c>'
                if isinstance(v, (int, float))
                else f'<c r="{chr(65 + ci)}{ri}" t="inlineStr"><is><t>{html.escape(str(v), quote=False)}</t></is></c>'
                for ci, v in enumerate(row)
                if v is not None
            )
            + "</row>"
            for ri, row in enumerate(rows, 1)
        ]
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            f'<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f"<sheetData>{''.join(row_xml)}</sheetData></worksheet>",
        )
    return buf.getvalue()


def test_hostile_empty_zero_row_and_one_row_datasets(temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Verify 0-byte CSV errors cleanly while header-only 0-row and 1-row CSVs ingest and profile cleanly."""
    pipe = ingest.IngestPipeline(temp_project_store)
    empty_csv = tmp_path / "empty_0b.csv"
    empty_csv.write_bytes(b"")
    with pytest.raises(ingest.EmptyFileError, match="empty"):
        pipe.ingest_source("empty_0b", empty_csv)

    hdr_csv = tmp_path / "header_only.csv"
    hdr_csv.write_text("id,name\n", encoding="utf-8")
    res_zero = pipe.ingest_source("hdr_only", hdr_csv)
    assert res_zero.row_count == 0
    assert (
        _run_and_wait_job(temp_project_store, "profile", {"source_name": "hdr_only"}, profile.run_profile_job).status
        == "done"
    )

    one_csv = tmp_path / "one_row.csv"
    one_csv.write_text("id,name\n1,Alice\n", encoding="utf-8")
    res_one = pipe.ingest_source("one_row", one_csv)
    assert res_one.row_count == 1
    assert (
        _run_and_wait_job(temp_project_store, "profile", {"source_name": "one_row"}, profile.run_profile_job).status
        == "done"
    )
    cached = profile.get_profile_cache(temp_project_store.get_duckdb_connection(), "one_row")
    assert cached is not None
    assert cached.row_count == 1


def test_hostile_500_column_wide_table_ingest_and_profile(temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Verify a 500-column CSV ingests cleanly without DuckDB stack overflow and profiles representative columns."""
    cols = ["id", *(f"c_{i}" for i in range(499))]
    row1 = ["1", *(f"v_{i}" for i in range(499))]
    row2 = ["2", *(f"w_{i}" for i in range(499))]
    wide_csv = tmp_path / "wide_500.csv"
    wide_csv.write_text("\n".join((",".join(cols), ",".join(row1), ",".join(row2))) + "\n", encoding="utf-8")

    res = ingest.IngestPipeline(temp_project_store).ingest_source("wide_500", wide_csv)
    assert res.row_count == 2
    assert len(cols) == 500
    assert res.column_count >= 500

    con = temp_project_store.get_duckdb_connection()
    described = [str(r[0]) for r in con.execute('DESCRIBE "src_wide_500"').fetchall() if str(r[0]) != "__row"]
    assert len(described) == 500
    assert con.execute('SELECT "id", "c_0", "c_249", "c_498" FROM "src_wide_500" ORDER BY "id"').fetchall() == [
        (1, "v_0", "v_249", "v_498"),
        (2, "w_0", "w_249", "w_498"),
    ]

    sample_cols = [
        "id",
        *(f"c_{i}" for i in (0, 1, 2, 10, 50, 100, 150, 200, 249, 250, 300, 350, 400, 450, 494, 495, 496, 497, 498)),
    ]
    prof_job = _run_and_wait_job(
        temp_project_store, "profile", {"source_name": "wide_500", "columns": sample_cols}, profile.run_profile_job
    )
    assert prof_job.status == "done"
    cached = profile.get_profile_cache(con, "wide_500")
    assert cached is not None
    assert len(cached.columns) == len(sample_cols)


@pytest.mark.parametrize(
    ("tag", "raw_bytes", "expect_err"),
    [
        ("utf8_bom", b"\xef\xbb\xbfid,name\n1,Alice\n2,Bob\n", False),
        ("utf16_le_bom", b"\xff\xfe" + "id,name\n1,Alice\n2,Bob\n".encode("utf-16-le"), False),
        ("utf16_be_bom", b"\xfe\xff" + "id,name\n1,Alice\n2,Bob\n".encode("utf-16-be"), False),
        ("utf16_le_trunc", b"\xff\xfe" + "id,name\n1,Alice\n".encode("utf-16-le")[:-1], False),
        ("utf16_be_trunc", b"\xfe\xff" + "id,name\n1,Alice\n".encode("utf-16-be")[:-1], False),
        ("utf8_bom_invalid", b"\xef\xbb\xbfid,name\n1,A\xff\xfeB\n", True),
    ],
)
def test_hostile_bom_and_malformed_utf16_csvs(
    temp_project_store: ProjectStore, tmp_path: Path, tag: str, raw_bytes: bytes, expect_err: bool
) -> None:
    """Verify UTF-8/UTF-16 LE/BE BOM, truncated UTF-16, and invalid UTF-8 byte sequences behave safely."""
    csv_file = tmp_path / f"{tag}.csv"
    csv_file.write_bytes(raw_bytes)
    pipe = ingest.IngestPipeline(temp_project_store)

    if expect_err:
        with pytest.raises(ingest.CorruptedFileError, match=r"Invalid unicode|inspecting"):
            pipe.ingest_source(f"s_{tag}", csv_file)
        return

    res = pipe.ingest_source(f"s_{tag}", csv_file)
    assert res.row_count >= 1
    assert "id" in res.columns
    assert "\ufeffid" not in res.columns


def test_hostile_rtl_bidi_combining_and_mixed_script_unicode(temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Verify RTL override, combining marks, fullwidth NFKC, and mixed-script confusables ingest, profile, and normalize."""
    uni_csv = tmp_path / "hostile_unicode.csv"
    uni_csv.write_text(
        "id,name\n1,\u202eevil\u202c\n2,e\u0301clair\n3,A\u0430lice\n4,\uff21\uff4c\uff49\uff43\uff45\n",
        encoding="utf-8",
    )
    res = ingest.IngestPipeline(temp_project_store).ingest_source("hostile_uni", uni_csv)
    assert res.row_count == 4

    assert (
        _run_and_wait_job(temp_project_store, "profile", {"source_name": "hostile_uni"}, profile.run_profile_job).status
        == "done"
    )
    con = temp_project_store.get_duckdb_connection()
    cached = profile.get_profile_cache(con, "hostile_uni")
    assert cached is not None
    name_prof = next(c for c in cached.columns if c.column_name == "name")
    assert name_prof.junk_stats is not None
    assert name_prof.junk_stats.mixed_script_count >= 1
    assert "mixed_script_confusables" in name_prof.junk_stats.detected_patterns

    raw_vals = [str(r[0]) for r in con.execute('SELECT "name" FROM "src_hostile_uni" ORDER BY id').fetchall()]
    macro = MacroDefinition(
        id="m_nfkc", name="NFKC", input_column="name", output_column="name_norm", steps=[MacroStep(type="nfkc")]
    )
    pv = preview_macro_transformations(macro=macro, sample_values=raw_vals, con=con)
    assert pv.output_values[1] == "\u00e9clair"
    assert pv.output_values[3] == "Alice"


def test_hostile_formula_injection_csv_and_xlsx_roundtrip(temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Verify formula payloads round-trip safely on CSV/XLSX ingest and receive OWASP sanitization on export."""
    payloads = ["=CMD|'/C calc'!A0", "+1+1", "-2+3", "@SUM(A1:A2)"]
    pipe = ingest.IngestPipeline(temp_project_store)
    con = temp_project_store.get_duckdb_connection()

    csv_in = tmp_path / "formula_in.csv"
    csv_in.write_text(
        "id,payload\n" + "\n".join(f"{i},{p}" for i, p in enumerate(payloads, 1)) + "\n", encoding="utf-8"
    )
    xlsx_in = tmp_path / "formula_in.xlsx"
    xlsx_in.write_bytes(_build_xlsx_bytes([["id", "payload"], *[[i, p] for i, p in enumerate(payloads, 1)]]))

    assert pipe.ingest_source("csv_formula", csv_in).row_count == 4
    assert pipe.ingest_source("xlsx_formula", xlsx_in).row_count == 4
    expected_raw = list(enumerate(payloads, 1))
    assert con.execute('SELECT id, payload FROM "src_csv_formula" ORDER BY id').fetchall() == expected_raw
    assert con.execute('SELECT id, payload FROM "src_xlsx_formula" ORDER BY id').fetchall() == expected_raw

    out_csv = export.export_to_csv("sanitized_formula.csv", store=temp_project_store, table_name="src_xlsx_formula")
    out_xlsx = export.export_to_excel("sanitized_formula.xlsx", store=temp_project_store, table_name="src_csv_formula")

    csv_lines = out_csv.read_text(encoding="utf-8").splitlines()[1:]
    for line, raw in zip(csv_lines, payloads, strict=True):
        assert f"'{raw}" in line

    export.ensure_excel_extension(con)
    xlsx_rows = con.execute(f"SELECT id, payload FROM read_xlsx('{out_xlsx.as_posix()}', all_varchar=true)").fetchall()
    assert [str(r[1]) for r in xlsx_rows] == [f"'{p}" for p in payloads]
