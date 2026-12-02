"""Unit tests for 4-band holdout sampling, quarantine, worksheet export/import, blind waterfall lock, and HT CI95."""

from __future__ import annotations

import asyncio
import csv
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import splink.comparison_library as cl
from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy import text

import fused_engine.predict as pred_mod
import fused_engine.training as tr_mod
from fused_engine.api.routers.dashboard import compute_ht_f1_ci95
from fused_engine.errors import FuseProblemError
from fused_engine.jobs.context import JobContext
from fused_engine.jobs.manager import job_manager
from fused_engine.review import canonical_holdout_pair_key, materialize_holdout_candidates, materialize_round_candidates, sample_holdout_bands, sample_review_batch_cte
from fused_engine.storage.models import Job, LabelSet, ModelVersion, ReviewRound
from fused_engine.storage.store import ProjectStore

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from httpx import AsyncClient


@pytest.fixture
def t_store(tmp_path: Path) -> Generator[ProjectStore, None, None]:
    st_inst = ProjectStore(tmp_path / "tproj")
    st_inst.initialize_layout("Training Project")
    try:
        yield st_inst
    finally:
        st_inst.close()


def _exact(col: str) -> dict[str, Any]:
    return cast("dict[str, Any]", cast("Any", cl.ExactMatch(col).get_comparison("duckdb")).as_dict())


def _run_job(st_inst: ProjectStore, jid: str, kind: str, p: dict[str, Any], fn: Callable[[JobContext], None] = tr_mod.run_training_job) -> JobContext:
    with st_inst.get_sqlite_session() as s:
        s.add(Job(id=jid, kind=kind, status="running", params_json=p))
        s.commit()
    ctx = JobContext(job_id=jid, kind=kind, params=p, store=st_inst, cancel_flag=threading.Event())
    fn(ctx)
    return ctx


def _write_synthetic_holdout_parquets(tmp_path: Path) -> tuple[Path, Path, int]:
    b_pq = tmp_path / "blocked_slice_1_part_1.parquet"
    s_pq = tmp_path / "scored_slice_1_part_1.parquet"
    blocked_rows: list[tuple[str, str, str]] = []
    scored_rows: list[tuple[str, str, str, str, float]] = []

    for i in range(550):
        blocked_rows.append(("0", f"src_a-__-{1000 + i}", f"src_b-__-{2000 + i}"))
    for i in range(50):
        blocked_rows.append(("0", f"src_a-__-{3000 + i}", f"src_b-__-{4000 + i}"))
        scored_rows.append(("src_a", str(3000 + i), "src_b", str(4000 + i), -6.5))
    for i in range(400):
        blocked_rows.append(("0", f"src_b-__-{5000 + i}", f"src_a-__-{6000 + i}"))
        scored_rows.append(("src_b", str(5000 + i), "src_a", str(6000 + i), -2.5 + (i % 10) * 0.2))
    for i in range(80):
        blocked_rows.append(("0", f"src_a-__-{7000 + i}", f"src_b-__-{8000 + i}"))
        scored_rows.append(("src_a", str(7000 + i), "src_b", str(8000 + i), 1.5))
    for i in range(300):
        blocked_rows.append(("0", f"src_a-__-{9000 + i}", f"src_b-__-{9500 + i}"))
        scored_rows.append(("src_a", str(9000 + i), "src_b", str(9500 + i), 6.2))

    pq.write_table(pa.table({"match_key": [r[0] for r in blocked_rows], "join_key_l": [r[1] for r in blocked_rows], "join_key_r": [r[2] for r in blocked_rows]}), b_pq)
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": [r[0] for r in scored_rows],
                "unique_id_l": [r[1] for r in scored_rows],
                "source_dataset_r": [r[2] for r in scored_rows],
                "unique_id_r": [r[3] for r in scored_rows],
                "match_weight": [r[4] for r in scored_rows],
            }
        ),
        s_pq,
    )
    return b_pq, s_pq, len(blocked_rows)


def test_sample_holdout_bands_anti_join_reservoir_and_round_robin(t_store: ProjectStore, tmp_path: Path) -> None:
    """Verify 4-band holdout sampling, streaming Band 0 ANTI JOIN on Splink join_key_l/r, <250 exhaustion, and round-robin interleave."""
    con = t_store.get_duckdb_connection()
    b_pq, s_pq, total_blocked = _write_synthetic_holdout_parquets(tmp_path)

    res = sample_holdout_bands(con, [b_pq], [s_pq], n_per_band=250, seed=42)
    assert res["kind"] == "holdout_4band"
    assert res["cutpoints"] == [-4.0, 0.0, 4.0]
    assert res["N_h"] == [600, 400, 80, 300]
    assert sum(res["N_h"]) == total_blocked
    assert res["n_sampled"] == [250, 250, 80, 250]
    assert len(res["record_ids"]) == 830 == len(res["pair_band"])
    assert all(k.startswith("src_a:::") and ":::src_b:::" in k for k in res["pair_band"])

    seq_bands = [res["pair_band"][pid] for pid in res["record_ids"]]
    assert seq_bands[: 4 * 80] == [0, 1, 2, 3] * 80
    assert seq_bands[4 * 80 :] == [0, 1, 3] * 170

    res_same = sample_holdout_bands(con, [b_pq], [s_pq], n_per_band=250, seed=42)
    res_diff = sample_holdout_bands(con, [b_pq], [s_pq], n_per_band=250, seed=99)
    assert res_same["record_ids"] == res["record_ids"]
    assert res_diff["record_ids"] != res["record_ids"]

    bhash = "holdout_test_bh"
    bdir = t_store.pairs_dir / bhash / "blocked"
    sdir = t_store.pairs_dir / bhash / "scored" / "v1"
    bdir.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pq.read_table(b_pq), bdir / "b1.parquet")
    pq.write_table(pq.read_table(s_pq), sdir / "s1.parquet")
    t_store.write_config({**t_store.read_config(), "active_blocking_hash": bhash, "active_model_version": "v1"})
    mv_stub = ModelVersion(version="v1", kind="em", blocking_hash=bhash, settings_json={"unique_id_column_name": "unique_id"})
    _, b_disc, s_disc = tr_mod.discover_holdout_pair_files(con, t_store, mv_stub, t_store.read_config())
    res_store = sample_holdout_bands(con, b_disc, s_disc, cutpoints=[-4.0, 0.0, 4.0], n_per_band=250, seed=42)
    assert res_store["N_h"] == [600, 400, 80, 300]
    assert res_store["record_ids"] == res["record_ids"]


def test_holdout_bands_partition_and_round_robin_invariants() -> None:
    """Property invariant: sum(N_h) equals unique blocked pairs, n_sampled[h] == min(N_h[h], k), and round-robin order holds."""
    pair_st = st.lists(
        st.tuples(st.integers(min_value=1, max_value=40), st.integers(min_value=41, max_value=80), st.floats(min_value=-18.0, max_value=18.0, allow_nan=False, allow_infinity=False)), min_size=1, max_size=60, unique_by=lambda t: (t[0], t[1])
    )

    @given(pairs=pair_st, k=st.integers(min_value=1, max_value=12), seed=st.integers(min_value=1, max_value=10000))
    @settings(max_examples=25, deadline=None)
    def _check(pairs: list[tuple[int, int, float]], k: int, seed: int) -> None:
        con = duckdb.connect(":memory:")
        try:
            con.register("b_tbl", pa.table({"join_key_l": [p[0] for p in pairs], "join_key_r": [p[1] for p in pairs]}))
            scored = [p for p in pairs if p[2] >= -4.0]
            con.register(
                "s_tbl", pa.table({"unique_id_l": pa.array([p[0] for p in scored], type=pa.int64()), "unique_id_r": pa.array([p[1] for p in scored], type=pa.int64()), "match_weight": pa.array([p[2] for p in scored], type=pa.float64())})
            )
            res = sample_holdout_bands(con, "b_tbl", "s_tbl", n_per_band=k, seed=seed)
            assert sum(res["N_h"]) == len(pairs)
            assert res["n_sampled"] == [min(nh, k) for nh in res["N_h"]]
            assert len(res["record_ids"]) == sum(res["n_sampled"]) == len(res["pair_band"])
            expected_rr = [b for i in range(max(res["n_sampled"], default=0)) for b in range(4) if i < res["n_sampled"][b]]
            assert [res["pair_band"][pid] for pid in res["record_ids"]] == expected_rr
        finally:
            con.close()

    _check()


def test_sample_holdout_bands_deduplicates_multi_rule_blocked_pairs_in_band0() -> None:
    """Verify _band0_rel_sql deduplicates duplicate and reversed canonical pairs in blocked_src so N_h[0] is exact."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE b_dup (unique_id_l VARCHAR, unique_id_r VARCHAR); "
            "INSERT INTO b_dup VALUES ('1','2'),('1','2'),('2','1'),('1','3'),('3','1'),('2','3'),('2','3'); "
            "CREATE TABLE s_dup (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO s_dup VALUES ('1','2',2.0);"
        )
        res = sample_holdout_bands(con, "b_dup", "s_dup", cutpoints=(-4.0, 0.0, 4.0), n_per_band=10, seed=42)
        assert res["N_h"] == [2, 0, 1, 0]
        assert len(res["record_ids"]) == 3
    finally:
        con.close()


async def _seed_and_run_holdout_benchmark(client: AsyncClient, store: ProjectStore) -> tuple[str, str, str, list[str]]:
    con = store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_ho (unique_id VARCHAR, fn VARCHAR, sn VARCHAR, notes_raw VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_ho VALUES "
        "('-42', 'Alice', 'Smith', '=CMD|'' /C calc''!A0', 'c1'), "
        "('+447911123456', 'Alice', 'Smith', '+SUM(1,2)', 'c1'), "
        "('@bob', 'Alicia', 'Smith', 'normal text', 'c1'), "
        "('acct:10', 'Bob', 'Smith', '@evil()', 'c2'), "
        "('acct:20', 'Cara', 'Smith', '-1+2', 'c3'), "
        "('6', 'Dan', 'Jones', 'ok', 'c4'), "
        "('7', 'Dan', 'Jones', 'ok2', 'c4')"
    )
    store.write_config({**store.read_config(), "sources": [{"name": "ho", "truth_col": "cluster"}], "link_mode": "dedupe_only", "blocking": ['l."sn" = r."sn"'], "comparisons": [_exact("fn"), _exact("sn")], "seed": 42})

    prior_hum_ls = str((await client.post("/api/v1/review/label-sets", json={"name": "Prior Human", "kind": "human"})).json()["id"])
    await client.post("/api/v1/review/labels", json={"label_set_id": prior_hum_ls, "uid_l": "6", "src_l": "ho", "uid_r": "7", "src_r": "ho", "clerical_match_score": 1.0, "queue_source": "manual"})

    r_q = await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 10, "seed": 42})
    assert r_q.status_code == 200
    q_body = r_q.json()
    assert q_body["status"] == "queued"
    assert bool(q_body["job_id"])
    jid = str(q_body["job_id"])

    def _wait_job_done() -> bool:
        with job_manager._condition:
            return job_manager._condition.wait_for(lambda: job_manager._is_id_free(jid), timeout=15.0)

    assert await asyncio.to_thread(_wait_job_done)
    with store.get_sqlite_session() as s:
        job_row = s.get(Job, jid)
        assert job_row is not None
        assert job_row.status == "done"

    r_ready = await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 10, "seed": 42})
    assert r_ready.status_code == 200
    ready_body = r_ready.json()
    assert ready_body["status"] == "ready"
    ho_round_id = str(ready_body["round_id"])
    ho_ls_id = str(ready_body["label_set_id"])
    assert ready_body["round"]["label_set_kind"] == "holdout"
    assert ready_body["round"]["metrics_delta"]["kind"] == "holdout_4band"
    assert bool(ready_body["round"]["metrics_delta"]["blocking_hash"])
    ho_record_ids = [str(x) for x in ready_body["round"]["record_ids"]]
    assert len(ho_record_ids) > 0
    assert "ho:::6:::ho:::7" not in ho_record_ids
    assert any("acct:10" in x for x in ho_record_ids)
    assert (store.project_dir / "review" / f"round_{ho_round_id}_candidates.parquet").is_file()
    return prior_hum_ls, ho_round_id, ho_ls_id, ho_record_ids


async def _verify_resample_quarantine_and_blind_slt(client: AsyncClient, store: ProjectStore, ho_round_id: str, ho_ls_id: str, ho_record_ids: list[str]) -> str:
    r_diff_n = await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 1, "seed": 42})
    assert r_diff_n.status_code == 200
    assert r_diff_n.json()["round_id"] != ho_round_id
    assert r_diff_n.json()["total_sampled"] <= 4
    newest_ho_ls = str(r_diff_n.json()["label_set_id"])
    newest_ho_rid = str(r_diff_n.json()["round_id"])

    r_bad_resamp = await client.post("/api/v1/review/holdout-sample", json={"cutpoints": [4.0, 0.0, -4.0], "force_resample": True})
    assert r_bad_resamp.status_code == 422
    with store.get_sqlite_session() as s:
        rr_newest = s.get(ReviewRound, newest_ho_rid)
        assert rr_newest is not None
        assert rr_newest.status == "in_progress"

    r_ret = await client.post(f"/api/v1/review/rounds/{ho_round_id}/retrain")
    assert r_ret.status_code == 409
    assert r_ret.json()["code"] == "HOLDOUT_RETRAIN_FORBIDDEN"
    r_bad_al = await client.post("/api/v1/review/rounds", json={"label_set_id": ho_ls_id, "sample_size": 5})
    assert r_bad_al.status_code == 409
    assert r_bad_al.json()["code"] == "HOLDOUT_ACTIVE_ROUND_FORBIDDEN"

    with pytest.raises(FuseProblemError) as exc_info:
        tr_mod.validate_training_params({"kind": "retrain_round", "label_set_id": ho_ls_id}, store)
    assert exc_info.value.status_code == 409
    assert exc_info.value.code == "HOLDOUT_RETRAIN_FORBIDDEN"

    colon_rec_id = next(x for x in ho_record_ids if "acct:10" in x)
    t_res = (await client.get("/api/v1/review/tool-ticket", params={"record_id": colon_rec_id, "round_id": ho_round_id, "scores_visible": True})).json()
    html_res = await client.get(t_res["url"], params={"scores_visible": True})
    assert html_res.status_code == 200
    assert "slt-blind-banner" in html_res.text
    return newest_ho_ls


async def _verify_worksheet_export_and_guards(client: AsyncClient, store: ProjectStore, tmp_path: Path, ho_round_id: str, ho_record_ids: list[str]) -> list[dict[str, str]]:
    bad_paths = (str(store.project_dir / "project.yaml"), str(store.project_dir / "outside_exports.csv"), "../../evil.csv", "C:evil.csv")
    for bad_dest in bad_paths:
        r_bad = await client.post(f"/api/v1/review/rounds/{ho_round_id}/export-worksheet", json={"destination_path": bad_dest, "format": "csv"})
        assert r_bad.status_code == 422

    ext_ws = tmp_path / "external_saved_ws.csv"
    r_ext = await client.post(f"/api/v1/review/rounds/{ho_round_id}/export-worksheet", json={"destination_path": str(ext_ws), "format": "csv"})
    assert r_ext.status_code == 200
    assert Path(r_ext.json()["path"]) == ext_ws.resolve()
    assert ext_ws.is_file()

    r_csv = await client.post(f"/api/v1/review/rounds/{ho_round_id}/export-worksheet", json={"destination_path": "ws_holdout.csv", "format": "csv"})
    assert r_csv.status_code == 200
    csv_path = Path(r_csv.json()["path"])
    assert csv_path.is_file()
    assert r_csv.json()["row_count"] == len(ho_record_ids)
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        ws_rows = list(csv.DictReader(fh))
    assert len(ws_rows) == len(ho_record_ids)

    ws_cols = set(ws_rows[0].keys())
    assert ws_cols.isdisjoint({"match_weight", "match_probability", "cluster", "cluster_l", "cluster_r", "band"})
    assert {"source_dataset_l", "unique_id_l", "source_dataset_r", "unique_id_r", "fn_l", "fn_r", "notes_raw_l", "notes_raw_r", "clerical_match_score", "note"}.issubset(ws_cols)

    exported_uids = {row["unique_id_l"] for row in ws_rows} | {row["unique_id_r"] for row in ws_rows}
    assert {"'-42", "'+447911123456", "'@bob", "acct:10"}.issubset(exported_uids)
    assert not any(u in {"-42", "+447911123456", "@bob"} for u in exported_uids)
    all_notes_cells = [row["notes_raw_l"] for row in ws_rows] + [row["notes_raw_r"] for row in ws_rows]
    assert any(cell.startswith(("'=CMD|", "'+SUM", "'@evil", "'-1+2")) for cell in all_notes_cells)
    assert not any(cell.startswith(("=CMD|", "+SUM", "@evil", "-1+2")) for cell in all_notes_cells if cell)

    r_xlsx = await client.post(f"/api/v1/review/rounds/{ho_round_id}/export-worksheet", json={"destination_path": "ws_holdout.xlsx", "format": "xlsx"})
    assert r_xlsx.status_code == 200
    assert Path(r_xlsx.json()["path"]).is_file()
    assert tr_mod._parse_round_pair_token("default:urn:1:default:200", "default") == ("default", "urn:1", "default", "200")
    return ws_rows


async def _verify_worksheet_import_and_al_quarantine(
    client: AsyncClient, store: ProjectStore, tmp_path: Path, ws_rows: list[dict[str, str]], ho_round_id: str, ho_ls_id: str, newest_ho_ls: str, prior_hum_ls: str, ho_record_ids: list[str]
) -> None:
    annotated_csv = tmp_path / "annotated_ws.csv"
    with annotated_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(ws_rows[0].keys()))
        writer.writeheader()
        for idx, row in enumerate(ws_rows):
            row["clerical_match_score"] = "1.0" if idx % 2 == 0 else "0.0"
            row["note"] = f"annotated_{idx}"
            writer.writerow(row)

    r_imp_no_rid = await client.post("/api/v1/review/labels/import", json={"file_path": str(annotated_csv), "kind": "holdout"})
    assert r_imp_no_rid.status_code == 200
    assert r_imp_no_rid.json()["label_set_id"] == newest_ho_ls

    r_imp = await client.post("/api/v1/review/labels/import", json={"file_path": str(annotated_csv), "kind": "holdout", "round_id": ho_round_id})
    assert r_imp.status_code == 200
    assert r_imp.json()["label_set_id"] == ho_ls_id
    assert r_imp.json()["imported_count"] == len(ws_rows)

    with store.get_sqlite_session() as s:
        ls_after = s.get(LabelSet, ho_ls_id)
        assert ls_after is not None
        assert ls_after.kind == "holdout"
        rr_after = s.get(ReviewRound, ho_round_id)
        assert rr_after is not None
        assert rr_after.status == "completed"
        pb_keys = set((rr_after.metrics_delta_json or {})["pair_band"].keys())
        lc_rows = s.execute(text("SELECT source_dataset_l, unique_id_l, source_dataset_r, unique_id_r, round_id FROM labels_current WHERE label_set_id = :lsid AND round_id = :rid"), {"lsid": ho_ls_id, "rid": ho_round_id}).all()
        assert len(lc_rows) == len(ws_rows)
        assert {f"{r[0]}:::{r[1]}:::{r[2]}:::{r[3]}" for r in lc_rows} == pb_keys

    store.get_duckdb_connection().execute("INSERT INTO src_ho VALUES ('8', 'Dan', 'Jones', 'extra', 'c4'), ('9', 'Dan', 'Jones', 'extra2', 'c4')")
    _run_job(store, "j_ho_p2", "score_full", {"mode": "full", "model_version": "v1", "num_chunks": 1, "score_floor": -20.0}, pred_mod.run_predict_job)
    r_al = await client.post("/api/v1/review/rounds", json={"label_set_id": prior_hum_ls, "sample_size": 10})
    assert r_al.status_code == 200
    ho_canon_pairs = {tuple(sorted(((p.split(":::")[0], p.split(":::")[1]), (p.split(":::")[2], p.split(":::")[3])))) for p in ho_record_ids}
    for aid in r_al.json()["record_ids"]:
        s_aid = str(aid)
        parts = s_aid.split(":::") if ":::" in s_aid else s_aid.split(":")
        al_pair = tuple(sorted(((parts[0], parts[1]), (parts[2], parts[3])))) if len(parts) == 4 else tuple(sorted((("ho", parts[0]), ("ho", parts[1]))))
        assert al_pair not in ho_canon_pairs


@pytest.mark.asyncio
async def test_holdout_api_quarantine_worksheet_export_import_and_benchmark_job(client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Verify /review/holdout-sample (prior training exclusion, benchmark + reuse + resample), 409 quarantine, colon/-/+/@ IDs, path guards, and worksheet round-trip."""
    prior_hum_ls, ho_round_id, ho_ls_id, ho_record_ids = await _seed_and_run_holdout_benchmark(client, temp_project_store)
    newest_ho_ls = await _verify_resample_quarantine_and_blind_slt(client, temp_project_store, ho_round_id, ho_ls_id, ho_record_ids)
    ws_rows = await _verify_worksheet_export_and_guards(client, temp_project_store, tmp_path, ho_round_id, ho_record_ids)
    await _verify_worksheet_import_and_al_quarantine(client, temp_project_store, tmp_path, ws_rows, ho_round_id, ho_ls_id, newest_ho_ls, prior_hum_ls, ho_record_ids)


@pytest.mark.asyncio
async def test_sync_holdout_sample_gates_score_pair_waterfall_chart(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify sync POST /review/holdout-sample locks POST /charts/score-pair until status cursor completes."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_wf (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_wf VALUES ('1','Alice'),('2','Alice'),('3','Bob'),('4','Bob');"
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE);"
        "INSERT INTO scored_pairs VALUES ('1','wf','2','wf',4.0,0.94),('3','wf','4','wf',1.0,0.66);"
    )
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "wf"}], "link_mode": "dedupe_only", "comparisons": [_exact("fn")], "seed": 42})
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", applied=True, settings_json={"link_type": "dedupe_only", "comparisons": [_exact("fn")]}))
        s.commit()

    pair_payload = {"uid_l": "1", "uid_r": "2", "src_l": "wf", "src_r": "wf"}
    r_ok = await client.post("/api/v1/charts/score-pair", json=pair_payload)
    assert r_ok.status_code == 200
    assert isinstance(r_ok.json()["spec"], dict)

    r_ho = await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 2, "seed": 42})
    assert r_ho.status_code == 200
    assert r_ho.json()["status"] == "ready"
    ho_rid = r_ho.json()["round_id"]

    r_locked = await client.post("/api/v1/charts/score-pair", json=pair_payload)
    assert r_locked.status_code == 409
    assert r_locked.json()["code"] == "HOLDOUT_BLIND_LOCKED"

    r_cur = await client.put(f"/api/v1/review/rounds/{ho_rid}/cursor", json={"current_index": 2, "status": "completed"})
    assert r_cur.status_code == 200
    assert r_cur.json()["status"] == "completed"
    r_unlocked = await client.post("/api/v1/charts/score-pair", json=pair_payload)
    assert r_unlocked.status_code == 200


@pytest.mark.asyncio
async def test_holdout_sample_resamples_when_project_seed_changes_with_empty_body(client: AsyncClient, temp_project_store: ProjectStore) -> None:
    """Verify changing cfg['seed'] via PUT /projects/settings causes POST /review/holdout-sample with {} to resample instead of reusing old seed round."""
    con = temp_project_store.get_duckdb_connection()
    src_vals = ", ".join(f"('{i}', 'Fn{i}', 'Smith')" for i in range(1, 21))
    pair_vals = ", ".join(f"('{i}', 'hs', '{i + 1}', 'hs', 2.0, 0.8)" for i in range(1, 20))
    con.execute(
        f"CREATE TABLE src_hs (unique_id VARCHAR, fn VARCHAR, sn VARCHAR); INSERT INTO src_hs VALUES {src_vals};"
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE);"
        f"INSERT INTO scored_pairs VALUES {pair_vals};"
    )
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "hs"}], "link_mode": "dedupe_only", "comparisons": [_exact("fn")], "seed": 42})
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", applied=True, settings_json={"link_type": "dedupe_only", "comparisons": [_exact("fn")]}))
        s.commit()

    r1 = await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 4})
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["round"]["metrics_delta"]["seed"] == 42

    r_reuse = await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 4})
    assert r_reuse.status_code == 200
    assert r_reuse.json()["round_id"] == b1["round_id"]

    r_set = await client.put("/api/v1/projects/settings", json={"seed": 99})
    assert r_set.status_code == 200

    r2 = await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 4})
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["round_id"] != b1["round_id"]
    assert b2["round"]["metrics_delta"]["seed"] == 99
    assert b2["round"]["record_ids"] != b1["round"]["record_ids"]


@pytest.mark.asyncio
async def test_partial_holdout_worksheet_import_resumes_at_first_unlabeled_row(client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Verify 3-of-4 holdout worksheet import sets current_index=1 with status=in_progress and completes on row 1 import."""
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "ho"}], "link_mode": "dedupe_only"})
    rec_ids = ["ho:::1:::ho:::2", "ho:::3:::ho:::4", "ho:::5:::ho:::6", "ho:::7:::ho:::8"]
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", applied=True))
        s.add(LabelSet(id="ls_part", name="HO Partial", kind="holdout"))
        s.add(ReviewRound(id="rr_part", label_set_id="ls_part", model_in_version="v1", status="in_progress", current_index=0, record_ids_json=rec_ids, metrics_delta_json={"kind": "holdout_4band", "pair_band": dict.fromkeys(rec_ids, 1)}))
        s.commit()

    p1 = tmp_path / "partial_ws.csv"
    p1.write_text("source_dataset_l,unique_id_l,source_dataset_r,unique_id_r,clerical_match_score,note\nho,1,ho,2,1.0,row0\nho,3,ho,4,,blank_row1\nho,5,ho,6,0.0,row2\nho,7,ho,8,1.0,row3\n", encoding="utf-8")
    r_p1 = await client.post("/api/v1/review/labels/import", json={"file_path": str(p1), "kind": "holdout", "round_id": "rr_part"})
    assert r_p1.status_code == 200
    assert r_p1.json()["imported_count"] == 3

    with temp_project_store.get_sqlite_session() as s:
        rr = s.get(ReviewRound, "rr_part")
        assert rr is not None
        assert rr.current_index == 1
        assert rr.status == "in_progress"
        assert (rr.metrics_delta_json or {}).get("decided_indices") == [0, 2, 3]

    p2 = tmp_path / "remaining_ws.csv"
    p2.write_text("source_dataset_l,unique_id_l,source_dataset_r,unique_id_r,clerical_match_score,note\nho,3,ho,4,0.0,row1\n", encoding="utf-8")
    r_p2 = await client.post("/api/v1/review/labels/import", json={"file_path": str(p2), "kind": "holdout", "round_id": "rr_part"})
    assert r_p2.status_code == 200
    assert r_p2.json()["imported_count"] == 1

    with temp_project_store.get_sqlite_session() as s:
        rr = s.get(ReviewRound, "rr_part")
        assert rr is not None
        assert rr.current_index == 4
        assert rr.status == "completed"
        assert (rr.metrics_delta_json or {}).get("decided_indices") == [0, 1, 2, 3]
        cnt = s.execute(text("SELECT COUNT(*) FROM labels_current WHERE label_set_id = 'ls_part' AND round_id = 'rr_part'")).scalar_one()
        assert cnt == 4


def test_compute_ht_f1_ci95_finite_population_and_incomplete_band_guards() -> None:
    """Verify Woodruff-linearized stratified HT 95% CI yields 0 when N_h == n_h, positive CI when N_h > n_h, and None on unlabelled non-empty bands."""
    rows = [
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": -6.0, "found_by_blocking_rules": True},
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": -5.0, "found_by_blocking_rules": True},
        {"band_id": 1, "clerical_match_score": 1.0, "match_weight": 2.0, "found_by_blocking_rules": True},
        {"band_id": 1, "clerical_match_score": 0.0, "match_weight": 1.5, "found_by_blocking_rules": True},
    ]
    assert compute_ht_f1_ci95(rows, [2.0, 2.0, 0.0, 0.0], 0.0) == 0.0
    ci_pos = compute_ht_f1_ci95(rows, [200.0, 100.0, 0.0, 0.0], 0.0)
    assert ci_pos is not None
    assert 0.0 < ci_pos <= 1.0
    assert compute_ht_f1_ci95(rows, [200.0, 100.0, 50.0, 0.0], 0.0) is None
    assert compute_ht_f1_ci95(rows, [], 0.0) is None
    assert compute_ht_f1_ci95([rows[0], rows[2], rows[3]], [200.0, 100.0, 0.0, 0.0], 0.0) is None
    assert compute_ht_f1_ci95([rows[0], rows[1]], [200.0, 0.0, 0.0, 0.0], 0.0) is None


@pytest.mark.asyncio
async def test_holdout_worksheet_owasp_sanitizes_source_and_uid_and_aligns_reimport(client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path) -> None:
    """Verify worksheet export prefixes formula-leading source_dataset_l/r and unique_id_l/r and aligns both on re-import."""
    con = temp_project_store.get_duckdb_connection()
    con.execute("CREATE TABLE \"src_-ext\" (unique_id VARCHAR, fn VARCHAR); INSERT INTO \"src_-ext\" VALUES ('=CMD|1', 'Alice'), ('+99', 'Alicia')")
    temp_project_store.write_config({**temp_project_store.read_config(), "sources": [{"name": "-ext", "table": "src_-ext"}], "link_mode": "dedupe_only"})
    rec_key = "-ext:::=CMD|1:::-ext:::+99"
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", applied=True))
        s.add(LabelSet(id="ls_cwe", name="CWE1236", kind="holdout"))
        s.add(ReviewRound(id="rr_cwe", label_set_id="ls_cwe", model_in_version="v1", status="in_progress", record_ids_json=[rec_key], metrics_delta_json={"kind": "holdout_4band", "pair_band": {rec_key: 2}}))
        s.commit()

    ws_csv = tmp_path / "cwe_ws.csv"
    r_exp = await client.post("/api/v1/review/rounds/rr_cwe/export-worksheet", json={"destination_path": str(ws_csv), "format": "csv"})
    assert r_exp.status_code == 200
    with ws_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["source_dataset_l"] == "'-ext"
    assert rows[0]["source_dataset_r"] == "'-ext"
    assert {rows[0]["unique_id_l"], rows[0]["unique_id_r"]} == {"'=CMD|1", "'+99"}

    rows[0]["clerical_match_score"] = "1.0"
    annotated = tmp_path / "cwe_ws_done.csv"
    with annotated.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerow(rows[0])

    r_imp = await client.post("/api/v1/review/labels/import", json={"file_path": str(annotated), "kind": "holdout", "round_id": "rr_cwe"})
    assert r_imp.status_code == 200
    with temp_project_store.get_sqlite_session() as s:
        rr = s.get(ReviewRound, "rr_cwe")
        assert rr is not None
        assert rr.status == "completed"
        lc = s.execute(text("SELECT source_dataset_l, unique_id_l, source_dataset_r, unique_id_r FROM labels_current WHERE round_id = 'rr_cwe'")).fetchone()
        assert lc == ("-ext", "+99", "-ext", "=CMD|1") or lc == ("-ext", "=CMD|1", "-ext", "+99")


def test_sample_holdout_bands_separates_count_and_uses_pair_id_hash(tmp_path: Path) -> None:
    """Verify holdout 4-band sampler separates COUNT(*) from ORDER BY LIMIT and groups/anti-joins on 64-bit UBIGINT pair_id."""
    b_pq, s_pq, total_blocked = _write_synthetic_holdout_parquets(tmp_path)
    raw_con = duckdb.connect(":memory:")
    executed_sql: list[str] = []

    class _SpyCon:
        def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
            executed_sql.append(sql)
            return raw_con.execute(sql, *args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(raw_con, name)

    try:
        spy: Any = _SpyCon()
        res = sample_holdout_bands(spy, [b_pq], [s_pq], n_per_band=50, seed=42)
        assert res["N_h"] == [600, 400, 80, 300]
        assert sum(res["N_h"]) == total_blocked
        assert res["n_sampled"] == [50, 50, 50, 50]

        assert all("COUNT(*) OVER ()" not in q for q in executed_sql)
        assert any("GROUP BY pair_id" in q and "::UBIGINT AS pair_id" in q for q in executed_sql)
        assert any("ANTI JOIN" in q and "b.pair_id = s.pair_id" in q and "GROUP BY b.pair_id" in q for q in executed_sql)
        assert all("GROUP BY canon_src_l, uid_l, canon_src_r, uid_r" not in q for q in executed_sql)
        assert all("GROUP BY b.canon_src_l, b.uid_l, b.canon_src_r, b.uid_r" not in q for q in executed_sql)

        # Fallback without blocked_src also groups on pair_id and returns exact counts
        executed_sql.clear()
        res_no_blk = sample_holdout_bands(spy, None, [s_pq], n_per_band=25, seed=42)
        assert res_no_blk["N_h"] == [50, 400, 80, 300]
        assert res_no_blk["n_sampled"] == [25, 25, 25, 25]
        assert all("COUNT(*) OVER ()" not in q for q in executed_sql)
        assert all("GROUP BY canon_src_l, uid_l, canon_src_r, uid_r" not in q for q in executed_sql)
    finally:
        raw_con.close()


def test_review_source_meta_validation_empty_generators_and_batch_strata(tmp_path: Path) -> None:
    """Verify review.py source path variants, validation guards, empty generators, pair dedup, strata mixes, and candidate materialization."""
    con = duckdb.connect(":memory:")
    try:
        b_pq, s_pq, _ = _write_synthetic_holdout_parquets(tmp_path)
        s_dir = tmp_path / "s_dir"
        s_dir.mkdir()
        pq.write_table(pq.read_table(s_pq), s_dir / "part.parquet")
        empty_dir = tmp_path / "empty_dir"
        empty_dir.mkdir()

        res_single = sample_holdout_bands(con, b_pq, s_dir, n_per_band=5, seed=7, seen_pairs=[("bad_len",), ("src_a", "3000", "src_b", "4000"), ("src_b", "4000", "src_a", "3000")])
        assert res_single["N_h"][0] == 599

        for b_arg, s_arg, cuts, n_b, err_pat in (
            ([tmp_path / "missing.parquet"], [s_pq], (-4.0, 0.0, 4.0), 5, "No valid Parquet"),
            ([b_pq], empty_dir, (-4.0, 0.0, 4.0), 5, "No Parquet files"),
            ([b_pq], None, (-4.0, 0.0, 4.0), 5, "scored_files or scored_pairs"),
            ([b_pq], [s_pq], (-4.0, 0.0), 5, "Expected exactly 3 cutpoints"),
            ([b_pq], [s_pq], (-4.0, float("nan"), 4.0), 5, "finite floats"),
            ([b_pq], [s_pq], (-4.0, 0.0, float("inf")), 5, "finite floats"),
            ([b_pq], [s_pq], (0.0, 0.0, 4.0), 5, "strictly ascending"),
            ([b_pq], [s_pq], (-4.0, 2.0, 2.0), 5, "strictly ascending"),
            ([b_pq], [s_pq], (-4.0, 0.0, 4.0), 0, "must be positive"),
        ):
            with pytest.raises(ValueError, match=err_pat):
                sample_holdout_bands(con, b_arg, s_arg, cutpoints=cuts, n_per_band=n_b)

        assert canonical_holdout_pair_key("", "2", "", "1") == ("default", "1", "default", "2", "default:::1:::default:::2")

        assert sample_review_batch_cte(con, s_pq, batch_size=0) == []
        empty_gen: tuple[str, ...] = ()
        strat_only = sample_review_batch_cte(con, s_pq, batch_size=4, mix_uncertain=0.0, mix_random=1.0, mix_suspicious=0.0, seen_uids=iter(empty_gen), seen_pairs=iter(empty_gen))
        assert len(strat_only) == 4
        assert all(r["stratum"] == "stratified" for r in strat_only)

        unc_only = sample_review_batch_cte(con, s_pq, batch_size=4, mix_uncertain=1.0, mix_random=0.0, mix_suspicious=0.0, dedup_pairs=True)
        assert len(unc_only) == 4
        assert all(r["stratum"] == "uncertain" for r in unc_only)

        zero_mix = sample_review_batch_cte(con, s_pq, batch_size=3, mix_uncertain=0.0, mix_random=0.0, mix_suspicious=0.0)
        assert len(zero_mix) == 3

        empty_cands = materialize_round_candidates(con, s_pq, [], tmp_path / "empty_cands.parquet")
        assert pq.read_table(empty_cands).num_rows == 0
        empty_ho = materialize_holdout_candidates(con, [], tmp_path / "empty_ho.parquet")
        assert pq.read_table(empty_ho).num_rows == 0

        custom_ho = materialize_holdout_candidates(con, [{"canon_src_l": "src_a", "uid_l": "1", "canon_src_r": "src_b", "uid_r": "2", "match_weight": 1.5, "match_probability": 0.7}], tmp_path / "custom_ho.parquet", preferred_uid="cust_id")
        custom_tbl = pq.read_table(custom_ho)
        assert {"cust_id_l", "cust_id_r", "unique_id_l", "unique_id_r"}.issubset(set(custom_tbl.column_names))

        con.execute("CREATE TABLE scored_edge (src_l VARCHAR, join_key_l VARCHAR, src_r VARCHAR, join_key_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)")
        con.execute("INSERT INTO scored_edge VALUES ('', 'plain1', NULL, 'plain2', -8.0, NULL), ('s1', 's1-__-10', 's2', 's2-__-20', 2.0, NULL)")
        ho_empty_blk = sample_holdout_bands(con, [], "scored_edge", n_per_band=5, seed=11, default_source="fallback_src")
        assert ho_empty_blk["N_h"] == [1, 0, 1, 0]
        assert ho_empty_blk["pairs"][0]["canon_src_l"] == "fallback_src"

        c_neg_inf = pq.read_table(materialize_round_candidates(con, "scored_edge", ["plain1", "s1-__-10"], tmp_path / "c_ninf.parquet", min_weight=float("-inf"), top_k=1))
        assert c_neg_inf.num_rows == 2
        c_pos_inf = pq.read_table(materialize_round_candidates(con, "scored_edge", ["plain1"], tmp_path / "c_pinf.parquet", min_weight=float("inf")))
        assert c_pos_inf.num_rows == 0
        c_nan = pq.read_table(materialize_round_candidates(con, "scored_edge", ["plain1"], tmp_path / "c_nan.parquet", min_weight=float("nan")))
        assert c_nan.num_rows == 0

        neg_mix = sample_review_batch_cte(con, s_pq, batch_size=5, mix_uncertain=0.5, mix_random=-0.5, mix_suspicious=0.5)
        assert len(neg_mix) == 5
    finally:
        con.close()
