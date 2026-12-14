"""Unit tests for 4-band holdout sampling, quarantine, worksheet export/import, blind waterfall lock, and HT CI95."""

from __future__ import annotations

import asyncio
import csv
import itertools
import logging
import math
import random
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import patch

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import splink.comparison_library as cl
from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy import text

import fused_engine.predict as pred_mod
import fused_engine.review as rev_mod
import fused_engine.training as tr_mod
from fused_engine import sqlutil as su
from fused_engine.api.routers.dashboard import (
    compute_ht_f1_ci95_bounds,
    compute_ht_manski_f1_bounds,
    compute_ht_precision_recall_ci95,
    ht_linearized_f1_variance,
    ht_linearized_precision_variance,
    ht_linearized_recall_variance,
)
from fused_engine.api.routers.dashboard_holdout_context import HoldoutEvalContext
from fused_engine.errors import FuseProblemError
from fused_engine.jobs.context import JobContext
from fused_engine.jobs.manager import job_manager
from fused_engine.review import (
    canonical_holdout_pair_key,
    materialize_holdout_candidates,
    materialize_round_candidates,
    sample_holdout_bands,
    sample_review_batch_cte,
)
from fused_engine.schemas import BenchmarkErrorPair
from fused_engine.splink_layer.training import compute_horvitz_thompson_truth_space_from_scored
from fused_engine.storage.models import Job, Label, LabelSet, ModelVersion, ReviewRound
from fused_engine.storage.store import ProjectStore
from tests.conftest import capped_examples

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


def _run_job(
    st_inst: ProjectStore,
    jid: str,
    kind: str,
    p: dict[str, Any],
    fn: Callable[[JobContext], None] = tr_mod.run_training_job,
) -> JobContext:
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

    pq.write_table(
        pa.table(
            {
                "match_key": [r[0] for r in blocked_rows],
                "join_key_l": [r[1] for r in blocked_rows],
                "join_key_r": [r[2] for r in blocked_rows],
            }
        ),
        b_pq,
    )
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
    mv_stub = ModelVersion(
        version="v1", kind="em", blocking_hash=bhash, settings_json={"unique_id_column_name": "unique_id"}
    )
    _, b_disc, s_disc = tr_mod.discover_holdout_pair_files(con, t_store, mv_stub, t_store.read_config())
    res_store = sample_holdout_bands(con, b_disc, s_disc, cutpoints=[-4.0, 0.0, 4.0], n_per_band=250, seed=42)
    assert res_store["N_h"] == [600, 400, 80, 300]
    assert res_store["record_ids"] == res["record_ids"]


def test_holdout_bands_partition_and_round_robin_invariants() -> None:
    """Property invariant: sum(N_h) equals unique blocked pairs, n_sampled[h] == min(N_h[h], k), and round-robin order holds."""
    pair_st = st.lists(
        st.tuples(
            st.integers(min_value=1, max_value=40),
            st.integers(min_value=41, max_value=80),
            st.floats(min_value=-18.0, max_value=18.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=1,
        max_size=60,
        unique_by=lambda t: (t[0], t[1]),
    )

    @given(pairs=pair_st, k=st.integers(min_value=1, max_value=12), seed=st.integers(min_value=1, max_value=10000))
    @settings(max_examples=capped_examples(25), deadline=None)
    def _check(pairs: list[tuple[int, int, float]], k: int, seed: int) -> None:
        con = duckdb.connect(":memory:")
        try:
            con.register("b_tbl", pa.table({"join_key_l": [p[0] for p in pairs], "join_key_r": [p[1] for p in pairs]}))
            scored = [p for p in pairs if p[2] >= -4.0]
            con.register(
                "s_tbl",
                pa.table(
                    {
                        "unique_id_l": pa.array([p[0] for p in scored], type=pa.int64()),
                        "unique_id_r": pa.array([p[1] for p in scored], type=pa.int64()),
                        "match_weight": pa.array([p[2] for p in scored], type=pa.float64()),
                    }
                ),
            )
            res = sample_holdout_bands(con, "b_tbl", "s_tbl", n_per_band=k, seed=seed)
            assert sum(res["N_h"]) == len(pairs)
            assert res["n_sampled"] == [min(nh, k) for nh in res["N_h"]]
            assert len(res["record_ids"]) == sum(res["n_sampled"]) == len(res["pair_band"])
            expected_rr = [
                b for i in range(max(res["n_sampled"], default=0)) for b in range(4) if i < res["n_sampled"][b]
            ]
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
    store.write_config(
        {
            **store.read_config(),
            "sources": [{"name": "ho", "truth_col": "cluster"}],
            "link_mode": "dedupe_only",
            "blocking": ['l."sn" = r."sn"'],
            "comparisons": [_exact("fn"), _exact("sn")],
            "seed": 42,
        }
    )

    prior_hum_ls = str(
        (await client.post("/api/v1/review/label-sets", json={"name": "Prior Human", "kind": "human"})).json()["id"]
    )
    await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": prior_hum_ls,
            "uid_l": "6",
            "src_l": "ho",
            "uid_r": "7",
            "src_r": "ho",
            "clerical_match_score": 1.0,
            "queue_source": "manual",
        },
    )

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


async def _verify_resample_quarantine_and_blind_slt(
    client: AsyncClient, store: ProjectStore, ho_round_id: str, ho_ls_id: str, ho_record_ids: list[str]
) -> str:
    r_diff_n = await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 1, "seed": 42})
    assert r_diff_n.status_code == 200
    assert r_diff_n.json()["round_id"] != ho_round_id
    assert r_diff_n.json()["total_sampled"] <= 4
    newest_ho_ls = str(r_diff_n.json()["label_set_id"])
    newest_ho_rid = str(r_diff_n.json()["round_id"])

    r_bad_resamp = await client.post(
        "/api/v1/review/holdout-sample", json={"cutpoints": [4.0, 0.0, -4.0], "force_resample": True}
    )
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
    t_res = (
        await client.get(
            "/api/v1/review/tool-ticket",
            params={"record_id": colon_rec_id, "round_id": ho_round_id, "scores_visible": True},
        )
    ).json()
    html_res = await client.get(t_res["url"], params={"scores_visible": True})
    assert html_res.status_code == 200
    assert "slt-blind-banner" in html_res.text
    return newest_ho_ls


async def _verify_worksheet_export_and_guards(
    client: AsyncClient, store: ProjectStore, tmp_path: Path, ho_round_id: str, ho_record_ids: list[str]
) -> list[dict[str, str]]:
    bad_paths = (
        str(store.project_dir / "project.yaml"),
        str(store.project_dir / "outside_exports.csv"),
        "../../evil.csv",
        "C:evil.csv",
    )
    for bad_dest in bad_paths:
        r_bad = await client.post(
            f"/api/v1/review/rounds/{ho_round_id}/export-worksheet",
            json={"destination_path": bad_dest, "format": "csv"},
        )
        assert r_bad.status_code == 422

    ext_ws = tmp_path / "external_saved_ws.csv"
    r_ext = await client.post(
        f"/api/v1/review/rounds/{ho_round_id}/export-worksheet", json={"destination_path": str(ext_ws), "format": "csv"}
    )
    assert r_ext.status_code == 200
    assert Path(r_ext.json()["path"]) == ext_ws.resolve()
    assert ext_ws.is_file()

    r_csv = await client.post(
        f"/api/v1/review/rounds/{ho_round_id}/export-worksheet",
        json={"destination_path": "ws_holdout.csv", "format": "csv"},
    )
    assert r_csv.status_code == 200
    csv_path = Path(r_csv.json()["path"])
    assert csv_path.is_file()
    assert r_csv.json()["row_count"] == len(ho_record_ids)
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        ws_rows = list(csv.DictReader(fh))
    assert len(ws_rows) == len(ho_record_ids)

    ws_cols = set(ws_rows[0].keys())
    assert ws_cols.isdisjoint({"match_weight", "match_probability", "cluster", "cluster_l", "cluster_r", "band"})
    assert {
        "source_dataset_l",
        "unique_id_l",
        "source_dataset_r",
        "unique_id_r",
        "fn_l",
        "fn_r",
        "notes_raw_l",
        "notes_raw_r",
        "clerical_match_score",
        "note",
    }.issubset(ws_cols)

    exported_uids = {row["unique_id_l"] for row in ws_rows} | {row["unique_id_r"] for row in ws_rows}
    assert {"'-42", "'+447911123456", "'@bob", "acct:10"}.issubset(exported_uids)
    assert not any(u in {"-42", "+447911123456", "@bob"} for u in exported_uids)
    all_notes_cells = [row["notes_raw_l"] for row in ws_rows] + [row["notes_raw_r"] for row in ws_rows]
    assert any(cell.startswith(("'=CMD|", "'+SUM", "'@evil", "'-1+2")) for cell in all_notes_cells)
    assert not any(cell.startswith(("=CMD|", "+SUM", "@evil", "-1+2")) for cell in all_notes_cells if cell)

    r_xlsx = await client.post(
        f"/api/v1/review/rounds/{ho_round_id}/export-worksheet",
        json={"destination_path": "ws_holdout.xlsx", "format": "xlsx"},
    )
    assert r_xlsx.status_code == 200
    assert Path(r_xlsx.json()["path"]).is_file()
    assert tr_mod._parse_round_pair_token("default:urn:1:default:200", "default") == (
        "default",
        "urn:1",
        "default",
        "200",
    )
    return ws_rows


async def _verify_worksheet_import_and_al_quarantine(
    client: AsyncClient,
    store: ProjectStore,
    tmp_path: Path,
    ws_rows: list[dict[str, str]],
    ho_round_id: str,
    ho_ls_id: str,
    newest_ho_ls: str,
    prior_hum_ls: str,
    ho_record_ids: list[str],
) -> None:
    annotated_csv = tmp_path / "annotated_ws.csv"
    with annotated_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(ws_rows[0].keys()))
        writer.writeheader()
        for idx, row in enumerate(ws_rows):
            row["clerical_match_score"] = "1.0" if idx % 2 == 0 else "0.0"
            row["note"] = f"annotated_{idx}"
            writer.writerow(row)

    r_imp_no_rid = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(annotated_csv), "kind": "holdout"}
    )
    assert r_imp_no_rid.status_code == 200
    assert r_imp_no_rid.json()["label_set_id"] == newest_ho_ls

    r_imp = await client.post(
        "/api/v1/review/labels/import",
        json={"file_path": str(annotated_csv), "kind": "holdout", "round_id": ho_round_id},
    )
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
        lc_rows = s.execute(
            text(
                "SELECT source_dataset_l, unique_id_l, source_dataset_r, unique_id_r, round_id FROM labels_current WHERE label_set_id = :lsid AND round_id = :rid"
            ),
            {"lsid": ho_ls_id, "rid": ho_round_id},
        ).all()
        assert len(lc_rows) == len(ws_rows)
        assert {f"{r[0]}:::{r[1]}:::{r[2]}:::{r[3]}" for r in lc_rows} == pb_keys

    store.get_duckdb_connection().execute(
        "INSERT INTO src_ho VALUES ('8', 'Dan', 'Jones', 'extra', 'c4'), ('9', 'Dan', 'Jones', 'extra2', 'c4')"
    )
    _run_job(
        store,
        "j_ho_p2",
        "score_full",
        {"mode": "full", "model_version": "v1", "num_chunks": 1, "score_floor": -20.0},
        pred_mod.run_predict_job,
    )
    r_al = await client.post("/api/v1/review/rounds", json={"label_set_id": prior_hum_ls, "sample_size": 10})
    assert r_al.status_code == 200
    ho_canon_pairs = {
        tuple(sorted(((p.split(":::")[0], p.split(":::")[1]), (p.split(":::")[2], p.split(":::")[3]))))
        for p in ho_record_ids
    }
    for aid in r_al.json()["record_ids"]:
        s_aid = str(aid)
        parts = s_aid.split(":::") if ":::" in s_aid else s_aid.split(":")
        al_pair = (
            tuple(sorted(((parts[0], parts[1]), (parts[2], parts[3]))))
            if len(parts) == 4
            else tuple(sorted((("ho", parts[0]), ("ho", parts[1]))))
        )
        assert al_pair not in ho_canon_pairs


@pytest.mark.asyncio
async def test_holdout_api_quarantine_worksheet_export_import_and_benchmark_job(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify /review/holdout-sample (prior training exclusion, benchmark + reuse + resample), 409 quarantine, colon/-/+/@ IDs, path guards, and worksheet round-trip."""
    prior_hum_ls, ho_round_id, ho_ls_id, ho_record_ids = await _seed_and_run_holdout_benchmark(
        client, temp_project_store
    )
    newest_ho_ls = await _verify_resample_quarantine_and_blind_slt(
        client, temp_project_store, ho_round_id, ho_ls_id, ho_record_ids
    )
    ws_rows = await _verify_worksheet_export_and_guards(
        client, temp_project_store, tmp_path, ho_round_id, ho_record_ids
    )
    await _verify_worksheet_import_and_al_quarantine(
        client, temp_project_store, tmp_path, ws_rows, ho_round_id, ho_ls_id, newest_ho_ls, prior_hum_ls, ho_record_ids
    )


@pytest.mark.asyncio
async def test_sync_holdout_sample_gates_score_pair_waterfall_chart(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify sync POST /review/holdout-sample locks POST /charts/score-pair until status cursor completes."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_wf (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_wf VALUES ('1','Alice'),('2','Alice'),('3','Bob'),('4','Bob');"
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE);"
        "INSERT INTO scored_pairs VALUES ('1','wf','2','wf',4.0,0.94),('3','wf','4','wf',1.0,0.66);"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "wf"}],
            "link_mode": "dedupe_only",
            "comparisons": [_exact("fn")],
            "seed": 42,
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                applied=True,
                settings_json={"link_type": "dedupe_only", "comparisons": [_exact("fn")]},
            )
        )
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

    # H4: premature completion without annotating sampled pairs is blocked with 409 HOLDOUT_INCOMPLETE
    r_premature = await client.put(
        f"/api/v1/review/rounds/{ho_rid}/cursor", json={"current_index": 2, "status": "completed"}
    )
    assert r_premature.status_code == 409
    assert r_premature.json()["code"] == "HOLDOUT_INCOMPLETE"

    ho_ls_id = str(r_ho.json()["label_set_id"])
    for uid_l, uid_r, score in (("1", "2", 1.0), ("3", "4", 0.0)):
        r_lbl = await client.post(
            "/api/v1/review/labels",
            json={
                "label_set_id": ho_ls_id,
                "round_id": ho_rid,
                "uid_l": uid_l,
                "src_l": "wf",
                "uid_r": uid_r,
                "src_r": "wf",
                "clerical_match_score": score,
                "queue_source": "holdout",
            },
        )
        assert r_lbl.status_code == 200

    r_cur = await client.put(f"/api/v1/review/rounds/{ho_rid}/cursor", json={"current_index": 2, "status": "completed"})
    assert r_cur.status_code == 200
    assert r_cur.json()["status"] == "completed"
    r_unlocked = await client.post("/api/v1/charts/score-pair", json=pair_payload)
    assert r_unlocked.status_code == 200


@pytest.mark.asyncio
async def test_holdout_sample_resamples_when_project_seed_changes_with_empty_body(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify changing cfg['seed'] via PUT /projects/settings causes POST /review/holdout-sample with {} to resample instead of reusing old seed round."""
    con = temp_project_store.get_duckdb_connection()
    src_vals = ", ".join(f"('{i}', 'Fn{i}', 'Smith')" for i in range(1, 21))
    pair_vals = ", ".join(f"('{i}', 'hs', '{i + 1}', 'hs', 2.0, 0.8)" for i in range(1, 20))
    con.execute(
        f"CREATE TABLE src_hs (unique_id VARCHAR, fn VARCHAR, sn VARCHAR); INSERT INTO src_hs VALUES {src_vals};"
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, source_dataset_l VARCHAR, unique_id_r VARCHAR, source_dataset_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE);"
        f"INSERT INTO scored_pairs VALUES {pair_vals};"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "hs"}],
            "link_mode": "dedupe_only",
            "comparisons": [_exact("fn")],
            "seed": 42,
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                applied=True,
                settings_json={"link_type": "dedupe_only", "comparisons": [_exact("fn")]},
            )
        )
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
async def test_partial_holdout_worksheet_import_resumes_at_first_unlabeled_row(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify 3-of-4 holdout worksheet import sets current_index=1 with status=in_progress and completes on row 1 import."""
    temp_project_store.write_config(
        {**temp_project_store.read_config(), "sources": [{"name": "ho"}], "link_mode": "dedupe_only"}
    )
    rec_ids = ["ho:::1:::ho:::2", "ho:::3:::ho:::4", "ho:::5:::ho:::6", "ho:::7:::ho:::8"]
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", applied=True))
        s.add(LabelSet(id="ls_part", name="HO Partial", kind="holdout"))
        s.add(
            ReviewRound(
                id="rr_part",
                label_set_id="ls_part",
                model_in_version="v1",
                status="in_progress",
                current_index=0,
                record_ids_json=rec_ids,
                metrics_delta_json={"kind": "holdout_4band", "pair_band": dict.fromkeys(rec_ids, 1)},
            )
        )
        s.commit()

    p1 = tmp_path / "partial_ws.csv"
    p1.write_text(
        "source_dataset_l,unique_id_l,source_dataset_r,unique_id_r,clerical_match_score,note\nho,1,ho,2,1.0,row0\nho,3,ho,4,,blank_row1\nho,5,ho,6,0.0,row2\nho,7,ho,8,1.0,row3\n",
        encoding="utf-8",
    )
    r_p1 = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(p1), "kind": "holdout", "round_id": "rr_part"}
    )
    assert r_p1.status_code == 200
    assert r_p1.json()["imported_count"] == 3

    with temp_project_store.get_sqlite_session() as s:
        rr = s.get(ReviewRound, "rr_part")
        assert rr is not None
        assert rr.current_index == 1
        assert rr.status == "in_progress"
        assert (rr.metrics_delta_json or {}).get("decided_indices") == [0, 2, 3]

    p2 = tmp_path / "remaining_ws.csv"
    p2.write_text(
        "source_dataset_l,unique_id_l,source_dataset_r,unique_id_r,clerical_match_score,note\nho,3,ho,4,0.0,row1\n",
        encoding="utf-8",
    )
    r_p2 = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(p2), "kind": "holdout", "round_id": "rr_part"}
    )
    assert r_p2.status_code == 200
    assert r_p2.json()["imported_count"] == 1

    with temp_project_store.get_sqlite_session() as s:
        rr = s.get(ReviewRound, "rr_part")
        assert rr is not None
        assert rr.current_index == 4
        assert rr.status == "completed"
        assert (rr.metrics_delta_json or {}).get("decided_indices") == [0, 1, 2, 3]
        cnt = s.execute(
            text("SELECT COUNT(*) FROM labels_current WHERE label_set_id = 'ls_part' AND round_id = 'rr_part'")
        ).scalar_one()
        assert cnt == 4


def test_compute_ht_f1_ci95_finite_population_and_incomplete_band_guards() -> None:
    """Verify Woodruff-linearized stratified HT 95% CI yields 0 when N_h == n_h, positive CI when N_h > n_h, and None on unlabelled non-empty bands."""
    rows = [
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": -6.0, "found_by_blocking_rules": True},
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": -5.0, "found_by_blocking_rules": True},
        {"band_id": 1, "clerical_match_score": 1.0, "match_weight": 2.0, "found_by_blocking_rules": True},
        {"band_id": 1, "clerical_match_score": 0.0, "match_weight": 1.5, "found_by_blocking_rules": True},
    ]
    assert compute_ht_f1_ci95_bounds(rows, [2.0, 2.0, 0.0, 0.0], 0.0)[0] == 0.0
    ci_pos = compute_ht_f1_ci95_bounds(rows, [200.0, 100.0, 0.0, 0.0], 0.0)[0]
    assert ci_pos is not None
    assert 0.0 < ci_pos <= 1.0
    assert compute_ht_f1_ci95_bounds(rows, [200.0, 100.0, 50.0, 0.0], 0.0)[0] is None
    assert compute_ht_f1_ci95_bounds(rows, [], 0.0)[0] is None
    assert compute_ht_f1_ci95_bounds([rows[0], rows[2], rows[3]], [200.0, 100.0, 0.0, 0.0], 0.0)[0] is None
    assert compute_ht_f1_ci95_bounds([rows[0], rows[1]], [200.0, 0.0, 0.0, 0.0], 0.0)[0] is None


@pytest.mark.asyncio
async def test_holdout_worksheet_owasp_sanitizes_source_and_uid_and_aligns_reimport(
    client: AsyncClient, temp_project_store: ProjectStore, tmp_path: Path
) -> None:
    """Verify worksheet export prefixes formula-leading source_dataset_l/r and unique_id_l/r and aligns both on re-import."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE \"src_-ext\" (unique_id VARCHAR, fn VARCHAR); INSERT INTO \"src_-ext\" VALUES ('=CMD|1', 'Alice'), ('+99', 'Alicia')"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "-ext", "table": "src_-ext"}],
            "link_mode": "dedupe_only",
        }
    )
    rec_key = "-ext:::=CMD|1:::-ext:::+99"
    with temp_project_store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", applied=True))
        s.add(LabelSet(id="ls_cwe", name="CWE1236", kind="holdout"))
        s.add(
            ReviewRound(
                id="rr_cwe",
                label_set_id="ls_cwe",
                model_in_version="v1",
                status="in_progress",
                record_ids_json=[rec_key],
                metrics_delta_json={"kind": "holdout_4band", "pair_band": {rec_key: 2}},
            )
        )
        s.commit()

    ws_csv = tmp_path / "cwe_ws.csv"
    r_exp = await client.post(
        "/api/v1/review/rounds/rr_cwe/export-worksheet", json={"destination_path": str(ws_csv), "format": "csv"}
    )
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

    r_imp = await client.post(
        "/api/v1/review/labels/import", json={"file_path": str(annotated), "kind": "holdout", "round_id": "rr_cwe"}
    )
    assert r_imp.status_code == 200
    with temp_project_store.get_sqlite_session() as s:
        rr = s.get(ReviewRound, "rr_cwe")
        assert rr is not None
        assert rr.status == "completed"
        lc = s.execute(
            text(
                "SELECT source_dataset_l, unique_id_l, source_dataset_r, unique_id_r FROM labels_current WHERE round_id = 'rr_cwe'"
            )
        ).fetchone()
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
        assert any(
            "ANTI JOIN" in q and "b.pair_id = s.pair_id" in q and "GROUP BY b.pair_id" in q for q in executed_sql
        )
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

        res_single = sample_holdout_bands(
            con,
            b_pq,
            s_dir,
            n_per_band=5,
            seed=7,
            seen_pairs=[("bad_len",), ("src_a", "3000", "src_b", "4000"), ("src_b", "4000", "src_a", "3000")],
        )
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

        assert canonical_holdout_pair_key("", "2", "", "1") == (
            "default",
            "1",
            "default",
            "2",
            "default:::1:::default:::2",
        )

        assert sample_review_batch_cte(con, s_pq, batch_size=0) == []
        empty_gen: tuple[str, ...] = ()
        strat_only = sample_review_batch_cte(
            con,
            s_pq,
            batch_size=4,
            mix_uncertain=0.0,
            mix_random=1.0,
            mix_suspicious=0.0,
            seen_uids=iter(empty_gen),
            seen_pairs=iter(empty_gen),
        )
        assert len(strat_only) == 4
        assert all(r["stratum"] == "stratified" for r in strat_only)

        unc_only = sample_review_batch_cte(
            con, s_pq, batch_size=4, mix_uncertain=1.0, mix_random=0.0, mix_suspicious=0.0, dedup_pairs=True
        )
        assert len(unc_only) == 4
        assert all(r["stratum"] == "uncertain" for r in unc_only)

        zero_mix = sample_review_batch_cte(
            con, s_pq, batch_size=3, mix_uncertain=0.0, mix_random=0.0, mix_suspicious=0.0
        )
        assert len(zero_mix) == 3

        empty_cands = materialize_round_candidates(con, s_pq, [], tmp_path / "empty_cands.parquet")
        assert pq.read_table(empty_cands).num_rows == 0
        empty_ho = materialize_holdout_candidates(con, [], tmp_path / "empty_ho.parquet")
        assert pq.read_table(empty_ho).num_rows == 0

        custom_ho = materialize_holdout_candidates(
            con,
            [
                {
                    "canon_src_l": "src_a",
                    "uid_l": "1",
                    "canon_src_r": "src_b",
                    "uid_r": "2",
                    "match_weight": 1.5,
                    "match_probability": 0.7,
                }
            ],
            tmp_path / "custom_ho.parquet",
            preferred_uid="cust_id",
        )
        custom_tbl = pq.read_table(custom_ho)
        assert {"cust_id_l", "cust_id_r", "unique_id_l", "unique_id_r"}.issubset(set(custom_tbl.column_names))

        con.execute(
            "CREATE TABLE scored_edge (src_l VARCHAR, join_key_l VARCHAR, src_r VARCHAR, join_key_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE)"
        )
        con.execute(
            "INSERT INTO scored_edge VALUES ('', 'plain1', NULL, 'plain2', -8.0, NULL), ('s1', 's1-__-10', 's2', 's2-__-20', 2.0, NULL)"
        )
        ho_empty_blk = sample_holdout_bands(
            con, [], "scored_edge", n_per_band=5, seed=11, default_source="fallback_src"
        )
        assert ho_empty_blk["N_h"] == [1, 0, 1, 0]
        assert ho_empty_blk["pairs"][0]["canon_src_l"] == "fallback_src"

        c_neg_inf = pq.read_table(
            materialize_round_candidates(
                con,
                "scored_edge",
                ["plain1", "s1-__-10"],
                tmp_path / "c_ninf.parquet",
                min_weight=float("-inf"),
                top_k=1,
            )
        )
        assert c_neg_inf.num_rows == 2
        c_pos_inf = pq.read_table(
            materialize_round_candidates(
                con, "scored_edge", ["plain1"], tmp_path / "c_pinf.parquet", min_weight=float("inf")
            )
        )
        assert c_pos_inf.num_rows == 0
        c_nan = pq.read_table(
            materialize_round_candidates(
                con, "scored_edge", ["plain1"], tmp_path / "c_nan.parquet", min_weight=float("nan")
            )
        )
        assert c_nan.num_rows == 0

        neg_mix = sample_review_batch_cte(
            con, s_pq, batch_size=5, mix_uncertain=0.5, mix_random=-0.5, mix_suspicious=0.5
        )
        assert len(neg_mix) == 5
    finally:
        con.close()


def test_h1_zero_hit_band0_guards_var_zero_and_folds_clopper_pearson_lower_bound() -> None:
    """Verify H1: var_f1 <= 0 on incomplete strata returns None (not 0.0) and folds 95% Clopper-Pearson zero-hit FN bound into ci_95.lower."""
    b0_tn = [
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": -6.0, "found_by_blocking_rules": True}
        for _ in range(250)
    ]
    b3_tp = [
        {"band_id": 3, "clerical_match_score": 1.0, "match_weight": 6.0, "found_by_blocking_rules": True}
        for _ in range(40)
    ]
    b3_fp = [
        {"band_id": 3, "clerical_match_score": 0.0, "match_weight": 5.0, "found_by_blocking_rules": True}
        for _ in range(10)
    ]
    rows_exhausted = b0_tn + b3_tp + b3_fp

    # Exhausted Band 3 (FPC=0) + 0/250 hits in Band 0 (N0=100250): var_f1 == 0 with incomplete sampling -> f1_ci95 is None, ci_95 carries CP bound
    sym, bounds = compute_ht_f1_ci95_bounds(rows_exhausted, [100_250.0, 0.0, 0.0, 50.0], 0.0)
    assert sym is None
    assert bounds is not None
    # PR43-15: simultaneous two-sided 95% CI uses alpha/2 = 0.025 in lower-tail Wendell-Schmee bound
    e_zero = 100_000.0 * (1.0 - math.pow(0.025, 1.0 / 250.0))
    exp_lo = round(80.0 / (90.0 + e_zero), 4)
    exp_hi = round(80.0 / 90.0, 4)
    assert bounds[0] == pytest.approx(exp_lo, abs=1e-4)
    assert bounds[1] == pytest.approx(exp_hi, abs=1e-4)

    # Incomplete Band 3 (positive Wald var) + huge Band 0 zero-hit tail > Wald hw -> f1_ci95 nulled, ci_95 keeps asymmetric [cp_lower, f1 + wald_hw]
    sym_rare, bounds_rare = compute_ht_f1_ci95_bounds(rows_exhausted, [100_250.0, 0.0, 0.0, 500.0], 0.0)
    assert sym_rare is None
    assert bounds_rare is not None
    assert bounds_rare[0] < 0.8889 - 0.1
    assert bounds_rare[1] > 0.8889

    # Small Band 0 unsampled tail <= Wald hw -> preserves symmetric f1_ci95
    sym_small, bounds_small = compute_ht_f1_ci95_bounds(rows_exhausted, [260.0, 0.0, 0.0, 500.0], 0.0)
    assert sym_small is not None
    assert sym_small > 0.0
    assert bounds_small is not None
    assert bounds_small[2] == pytest.approx(sym_small, abs=1e-4)


def test_h3_dedupe_only_uids_with_splink_delimiter_do_not_break_band0_anti_join() -> None:
    """Verify H3: dedupe_only UIDs containing '-__-' stay intact in Band-0 ANTI JOIN without double-counting."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE b_delim (match_key VARCHAR, join_key_l VARCHAR, join_key_r VARCHAR); "
            "INSERT INTO b_delim VALUES "
            "('0', 'dept-__-101', 'dept-__-102'), "
            "('0', 'dept-__-201', 'dept-__-202'), "
            "('0', 'dept-__-301', 'dept-__-302'); "
            "CREATE TABLE s_delim (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO s_delim VALUES ('dept-__-101', 'dept-__-102', 5.0), ('dept-__-201', 'dept-__-202', -1.5);"
        )
        res = sample_holdout_bands(
            con, "b_delim", "s_delim", cutpoints=(-4.0, 0.0, 4.0), n_per_band=10, seed=42, default_source="people"
        )
        assert res["N_h"] == [1, 1, 0, 1]
        assert sum(res["N_h"]) == 3
        uids_seen = {(p["canon_src_l"], p["uid_l"], p["canon_src_r"], p["uid_r"]) for p in res["pairs"]}
        assert uids_seen == {
            ("people", "dept-__-101", "people", "dept-__-102"),
            ("people", "dept-__-201", "people", "dept-__-202"),
            ("people", "dept-__-301", "people", "dept-__-302"),
        }

        # Single-source scored table carrying source_dataset_l/r matching default_source must still not split '-__-' UIDs
        con.execute(
            "CREATE TABLE s_delim_src (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO s_delim_src VALUES ('people', 'dept-__-101', 'people', 'dept-__-102', 5.0), ('people', 'dept-__-201', 'people', 'dept-__-202', -1.5);"
        )
        res_src = sample_holdout_bands(
            con, "b_delim", "s_delim_src", cutpoints=(-4.0, 0.0, 4.0), n_per_band=10, seed=42, default_source="people"
        )
        assert res_src["N_h"] == [1, 1, 0, 1]
        assert sum(res_src["N_h"]) == 3
        assert {(p["canon_src_l"], p["uid_l"], p["canon_src_r"], p["uid_r"]) for p in res_src["pairs"]} == uids_seen
    finally:
        con.close()


@pytest.mark.asyncio
async def test_h2_x3_holdout_sample_rejects_reuse_on_source_row_count_drift_and_h4_guards(
    client: AsyncClient, temp_project_store: ProjectStore
) -> None:
    """Verify H2/X3 holdout-sample resamples when source_row_counts drift, and H4 blocks all-Unsure cursor completion & partial NULL-truth auto-label."""
    con = temp_project_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_h4 (unique_id VARCHAR, fn VARCHAR, cluster VARCHAR); "
        "INSERT INTO src_h4 VALUES ('1','Alice','c1'),('2','Alice','c1'),('3','Bob',NULL),('4','Bob','c2');"
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('1','2',4.0,0.94),('3','4',1.0,0.66);"
    )
    temp_project_store.write_config(
        {
            **temp_project_store.read_config(),
            "sources": [{"name": "h4", "truth_col": "cluster"}],
            "link_mode": "dedupe_only",
            "comparisons": [_exact("fn")],
            "seed": 42,
        }
    )
    with temp_project_store.get_sqlite_session() as s:
        s.add(
            ModelVersion(
                version="v1",
                kind="em",
                blocking_hash="aaaa1111bbbb2222",
                applied=True,
                settings_json={"link_type": "dedupe_only", "comparisons": [_exact("fn")]},
            )
        )
        s.add(LabelSet(id="ls_stale_rc", name="StaleRC", kind="holdout"))
        s.flush()
        s.add(
            ReviewRound(
                id="rr_stale_rc",
                label_set_id="ls_stale_rc",
                model_in_version="v1",
                status="completed",
                record_ids_json=["h4:::1:::h4:::2"],
                metrics_delta_json={
                    "kind": "holdout_4band",
                    "cutpoints": [-4.0, 0.0, 4.0],
                    "n_per_band": 2,
                    "seed": 42,
                    "blocking_hash": "aaaa1111bbbb2222",
                    "source_row_counts": {"h4": 999},
                },
            )
        )
        s.commit()

    # X3: row count in DB is 4 != 999 -> must NOT reuse rr_stale_rc
    r_ho = await client.post("/api/v1/review/holdout-sample", json={"n_per_band": 2, "seed": 42})
    assert r_ho.status_code == 200
    assert r_ho.json()["round_id"] != "rr_stale_rc"
    rid = str(r_ho.json()["round_id"])
    lsid = str(r_ho.json()["label_set_id"])

    # H4: auto-label on holdout with NULL truth pair (3, 4) skips NULL truth and must NOT mark round completed
    r_al = await client.post(f"/api/v1/review/rounds/{rid}/auto-label")
    assert r_al.status_code == 200
    assert r_al.json()["status"] == "in_progress"
    assert r_al.json()["finished_at"] is None
    assert r_al.json()["labeled_count"] == 1

    # H4: completing with only 1 of 2 pairs annotated still returns 409 HOLDOUT_INCOMPLETE
    r_inc = await client.put(f"/api/v1/review/rounds/{rid}/cursor", json={"current_index": 2, "status": "completed"})
    assert r_inc.status_code == 409
    assert r_inc.json()["code"] == "HOLDOUT_INCOMPLETE"

    # H4: marking all pairs Unsure (0 decided) also returns 409 HOLDOUT_INCOMPLETE
    for ul, ur in (("1", "2"), ("3", "4")):
        r_u = await client.post(
            "/api/v1/review/labels",
            json={
                "label_set_id": lsid,
                "round_id": rid,
                "uid_l": ul,
                "src_l": "h4",
                "uid_r": ur,
                "src_r": "h4",
                "clerical_match_score": None,
                "queue_source": "holdout",
            },
        )
        assert r_u.status_code == 200
    r_all_u = await client.put(f"/api/v1/review/rounds/{rid}/cursor", json={"current_index": 2, "status": "completed"})
    assert r_all_u.status_code == 409
    assert r_all_u.json()["code"] == "HOLDOUT_INCOMPLETE"

    # Deciding pair (1,2) while leaving (3,4) Unsure -> 2/2 annotated, 1 decided -> completes & reports response_rate=0.5, n_unsure=1
    r_dec = await client.post(
        "/api/v1/review/labels",
        json={
            "label_set_id": lsid,
            "round_id": rid,
            "uid_l": "1",
            "src_l": "h4",
            "uid_r": "2",
            "src_r": "h4",
            "clerical_match_score": 1.0,
            "queue_source": "holdout",
        },
    )
    assert r_dec.status_code == 200
    r_ok = await client.put(f"/api/v1/review/rounds/{rid}/cursor", json={"current_index": 2, "status": "completed"})
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "completed"

    r_kpi = await client.get("/api/v1/dashboard/kpis", params={"evaluation_mode": "holdout"})
    assert r_kpi.status_code == 200
    assert r_kpi.json()["response_rate"] == pytest.approx(0.5)
    assert r_kpi.json()["n_unsure"] == 1


def _textbook_woodruff_var(
    pops: dict[int, float], sample_units: dict[int, list[tuple[int, int]]], g_tp: float, g_err: float
) -> float:
    total = 0.0
    for b, units in sample_units.items():
        n_h, n_pop = len(units), pops[b]
        if n_pop > n_h:
            zs = [g_tp * a + g_err * m for a, m in units]
            mean_z = sum(zs) / n_h
            s2_z = sum((z - mean_z) ** 2 for z in zs) / (n_h - 1)
            total += (n_pop * n_pop) * (1.0 - n_h / n_pop) * (s2_z / n_h)
    return total


def test_holdout_ht_linearized_variance_exact_enumeration() -> None:
    """Phase 2 Oracle: Exact enumeration over all prod_h C(N_h, n_h) = 900 stratified samples checks ht_linearized_f1_variance to 1e-12."""
    # Each unit is (a_i=is_TP, m_i=is_err) with a_i*m_i == 0
    strata: dict[int, list[tuple[int, int]]] = {
        0: [(0, 0), (0, 0), (0, 0), (0, 0), (0, 1), (0, 1)],  # N0=6, n0=2 -> 15
        1: [(1, 0), (1, 0), (0, 1), (0, 1), (0, 0)],  # N1=5, n1=2 -> 10
        2: [(1, 0), (1, 0), (1, 0), (0, 1)],  # N2=4, n2=2 -> 6
    }
    n_sizes = {0: 2, 1: 2, 2: 2}
    pops = {b: float(len(u)) for b, u in strata.items()}
    true_a = float(sum(a for u in strata.values() for a, _ in u))
    true_m = float(sum(m for u in strata.values() for _, m in u))
    true_d = 2.0 * true_a + true_m
    g_tp_true, g_err_true = (2.0 * true_m) / (true_d * true_d), (-2.0 * true_a) / (true_d * true_d)

    all_combos = list(itertools.product(*(itertools.combinations(strata[b], n_sizes[b]) for b in (0, 1, 2))))
    assert len(all_combos) == 900
    tp_hats: list[float] = []
    err_hats: list[float] = []
    z_hats: list[float] = []
    v_hats_true_g: list[float] = []

    for s0, s1, s2 in all_combos:
        s_map = {0: list(s0), 1: list(s1), 2: list(s2)}
        counts = {b: [len(u), sum(a for a, _ in u), sum(m for _, m in u)] for b, u in s_map.items()}
        tp_hat = sum((pops[b] / c[0]) * c[1] for b, c in counts.items())
        err_hat = sum((pops[b] / c[0]) * c[2] for b, c in counts.items())
        tp_hats.append(tp_hat)
        err_hats.append(err_hat)
        z_hats.append(g_tp_true * tp_hat + g_err_true * err_hat)
        v_hats_true_g.append(ht_linearized_f1_variance(pops, counts, true_a, true_m, true_d))

        denom = 2.0 * tp_hat + err_hat
        if denom > 0.0:
            g_tp_s, g_err_s = (2.0 * err_hat) / (denom * denom), (-2.0 * tp_hat) / (denom * denom)
            actual_v = ht_linearized_f1_variance(pops, counts, tp_hat, err_hat, denom)
            ref_v = _textbook_woodruff_var(pops, s_map, g_tp_s, g_err_s)
            assert math.isclose(actual_v, ref_v, rel_tol=1e-12, abs_tol=1e-12)

    assert math.isclose(sum(tp_hats) / len(tp_hats), true_a, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(sum(err_hats) / len(err_hats), true_m, rel_tol=1e-12, abs_tol=1e-12)
    mean_z = sum(z_hats) / len(z_hats)
    exact_var_z = sum((z - mean_z) ** 2 for z in z_hats) / len(z_hats)
    mean_v_hat = sum(v_hats_true_g) / len(v_hats_true_g)
    assert math.isclose(mean_v_hat, exact_var_z, rel_tol=1e-12, abs_tol=1e-12)


def _prod_ht_totals(
    con: duckdb.DuckDBPyConnection, rows: list[dict[str, Any]], pops: list[float], threshold_w: float
) -> tuple[float, float]:
    tbl = pa.table(
        {
            "clerical_match_score": pa.array([float(r["clerical_match_score"]) for r in rows], type=pa.float64()),
            "found_by_blocking_rules": pa.array([bool(r["found_by_blocking_rules"]) for r in rows], type=pa.bool_()),
            "match_weight": pa.array([float(r["match_weight"]) for r in rows], type=pa.float64()),
            "band_id": pa.array([int(r["band_id"]) for r in rows], type=pa.int32()),
        }
    )
    con.register("_mc_ht_in", tbl)
    try:
        recs = compute_horvitz_thompson_truth_space_from_scored(
            con, "SELECT clerical_match_score, found_by_blocking_rules, match_weight, band_id FROM _mc_ht_in", pops
        )
    finally:
        con.unregister("_mc_ht_in")
    op = next((r for r in recs if float(r["truth_threshold"]) >= threshold_w), None)
    if op is None:
        return 0.0, float(recs[-1]["p"]) if recs else 0.0
    return float(op["tp"]), float(op["fp"]) + float(op["fn"])


def _mc_dense_and_cross_model_check(n_seeds: int) -> None:
    # 4-band finite population: v1 scores define strata; v2 shifts weights across cutpoints
    spec = [
        (0, 800, 100, 24, -6.0, -2.0),
        (1, 400, 80, 40, -2.0, 1.5),
        (2, 300, 80, 210, 1.5, -1.0),
        (3, 300, 80, 285, 6.0, 5.0),
    ]
    pops = [float(s[1]) for s in spec]
    pop_by_band: dict[int, list[tuple[float, float, float]]] = {}
    for b, n_pop, _, n_pos, w1, w2 in spec:
        pop_by_band[b] = [(1.0 if i < n_pos else 0.0, w1, w2) for i in range(n_pop)]
    true_tp1 = sum(1 for units in pop_by_band.values() for y, w1, _ in units if y >= 0.5 and w1 >= 0.0)
    true_err1 = sum(1 for units in pop_by_band.values() for y, w1, _ in units if (y >= 0.5) != (w1 >= 0.0))
    true_f1 = (2.0 * true_tp1) / (2.0 * true_tp1 + true_err1)
    true_tp2 = sum(1 for units in pop_by_band.values() for y, _, w2 in units if y >= 0.5 and w2 >= 0.0)
    true_err2 = sum(1 for units in pop_by_band.values() for y, _, w2 in units if (y >= 0.5) != (w2 >= 0.0))

    tp1_est, err1_est, tp2_est, err2_est = list[float](), list[float](), list[float](), list[float]()
    covered = 0
    con = duckdb.connect(":memory:")
    try:
        for sd in range(1, n_seeds + 1):
            rng = random.Random(sd)
            rows_v1: list[dict[str, Any]] = []
            rows_v2: list[dict[str, Any]] = []
            for b, _, n_s, _, _, _ in spec:
                for y, w1, w2 in rng.sample(pop_by_band[b], n_s):
                    rows_v1.append(
                        {"band_id": b, "clerical_match_score": y, "match_weight": w1, "found_by_blocking_rules": True}
                    )
                    rows_v2.append(
                        {"band_id": b, "clerical_match_score": y, "match_weight": w2, "found_by_blocking_rules": True}
                    )
            t1, e1 = _prod_ht_totals(con, rows_v1, pops, 0.0)
            t2, e2 = _prod_ht_totals(con, rows_v2, pops, 0.0)
            tp1_est.append(t1)
            err1_est.append(e1)
            tp2_est.append(t2)
            err2_est.append(e2)
            _, bnd = compute_ht_f1_ci95_bounds(rows_v1, pops, 0.0)
            if bnd is not None and bnd[0] <= true_f1 <= bnd[1]:
                covered += 1
    finally:
        con.close()

    for est, truth in (
        (tp1_est, float(true_tp1)),
        (err1_est, float(true_err1)),
        (tp2_est, float(true_tp2)),
        (err2_est, float(true_err2)),
    ):
        mean_v = sum(est) / n_seeds
        se = math.sqrt(sum((x - mean_v) ** 2 for x in est) / (n_seeds - 1) / n_seeds)
        assert abs(mean_v - truth) <= 3.0 * se
    assert covered / n_seeds >= 0.89


def _mc_rare_event_and_hash_inclusion_check(n_seeds: int) -> None:
    # Rare-event Band-0 regime: N0=5000 with 5 hidden FNs (n0=100 -> ~90% zero-hit draws); Band 3 exhausted (45 TP, 5 FP)
    b0_pop = [(1.0 if i < 5 else 0.0, -6.0) for i in range(5000)]
    b3_pop = [(1.0 if i < 45 else 0.0, 6.0) for i in range(50)]
    true_f1_rare = 90.0 / 100.0
    rare_covered = 0
    zero_hit_draws = 0
    for sd in range(1, n_seeds + 1):
        rng = random.Random(1000 + sd)
        sample_b0 = rng.sample(b0_pop, 100)
        if all(y == 0.0 for y, _ in sample_b0):
            zero_hit_draws += 1
        rows = [
            {"band_id": 0, "clerical_match_score": y, "match_weight": w, "found_by_blocking_rules": True}
            for y, w in sample_b0
        ] + [
            {"band_id": 3, "clerical_match_score": y, "match_weight": w, "found_by_blocking_rules": True}
            for y, w in b3_pop
        ]
        sym, bnd = compute_ht_f1_ci95_bounds(rows, [5000.0, 0.0, 0.0, 50.0], 0.0)
        assert bnd is not None
        if all(y == 0.0 for y, _ in sample_b0):
            assert sym is None
        if bnd[0] <= true_f1_rare <= bnd[1]:
            rare_covered += 1
    assert zero_hit_draws > n_seeds * 0.75
    assert rare_covered / n_seeds >= 0.90

    # Empirical hash inclusion rates via DuckDB sample_holdout_bands
    con = duckdb.connect(":memory:")
    try:
        b_rows = [(str(i), str(i + 100)) for i in range(1, 51)]
        s_rows = [(str(i), str(i + 100), -2.0 if i <= 20 else (2.0 if i <= 35 else 6.0)) for i in range(1, 36)]
        con.register("mc_blk", pa.table({"join_key_l": [r[0] for r in b_rows], "join_key_r": [r[1] for r in b_rows]}))
        con.register(
            "mc_scr",
            pa.table(
                {
                    "unique_id_l": [r[0] for r in s_rows],
                    "unique_id_r": [r[1] for r in s_rows],
                    "match_weight": [r[2] for r in s_rows],
                }
            ),
        )
        hits: dict[str, int] = {}
        band_of: dict[str, int] = {}
        nh_ref = [15, 20, 15, 0]
        for sd in range(1, n_seeds + 1):
            res = sample_holdout_bands(con, "mc_blk", "mc_scr", cutpoints=(-4.0, 0.0, 4.0), n_per_band=5, seed=sd)
            nh_ref = list(res["N_h"])
            for pid, b in res["pair_band"].items():
                hits[pid] = hits.get(pid, 0) + 1
                band_of[pid] = int(b)
        assert len(hits) == 50
        for pid, cnt in hits.items():
            p_exp = 5.0 / nh_ref[band_of[pid]]
            se = math.sqrt(p_exp * (1.0 - p_exp) / n_seeds)
            assert abs((cnt / n_seeds) - p_exp) <= 4.0 * se
    finally:
        con.close()


def test_holdout_ht_monte_carlo_coverage_inclusion_and_cross_model_invariance() -> None:
    """Phase 2 Oracle: R=200-seed Monte Carlo verifies HT unbiasedness, dense + rare-event coverage, hash inclusion rates, and v1->v2 fixed-stratum invariance."""
    _mc_dense_and_cross_model_check(200)
    _mc_rare_event_and_hash_inclusion_check(200)


def _textbook_ratio_woodruff_var(
    pops: dict[int, float],
    sample_units: dict[int, list[tuple[int, int, int]]],
    ratio_hat: float,
    denom: float,
    *,
    kind: str,
) -> float:
    total = 0.0
    for b, units in sample_units.items():
        n_h, n_pop = len(units), pops[b]
        if n_pop > n_h:
            zs = [
                ((tp - ratio_hat * (tp + fp)) / denom)
                if kind == "precision"
                else ((tp - ratio_hat * (tp + fn)) / denom)
                for tp, fp, fn in units
            ]
            mean_z = sum(zs) / n_h
            s2_z = sum((z - mean_z) ** 2 for z in zs) / (n_h - 1)
            total += (n_pop * n_pop) * (1.0 - n_h / n_pop) * (s2_z / n_h)
    return total


def _check_pr_sample_exact_var(
    pops: dict[int, float], s_map: dict[int, list[tuple[int, int, int]]], counts: dict[int, list[int]]
) -> None:
    tp_hat = sum((pops[b] / c[0]) * c[1] for b, c in counts.items())
    fp_hat = sum((pops[b] / c[0]) * c[2] for b, c in counts.items())
    fn_hat = sum((pops[b] / c[0]) * c[3] for b, c in counts.items())
    if (d_p := tp_hat + fp_hat) > 0.0:
        act_p = ht_linearized_precision_variance(pops, counts, tp_hat, fp_hat)
        ref_p = _textbook_ratio_woodruff_var(pops, s_map, tp_hat / d_p, d_p, kind="precision")
        assert math.isclose(act_p, ref_p, rel_tol=1e-12, abs_tol=1e-12)
    if (d_r := tp_hat + fn_hat) > 0.0:
        act_r = ht_linearized_recall_variance(pops, counts, tp_hat, fn_hat)
        ref_r = _textbook_ratio_woodruff_var(pops, s_map, tp_hat / d_r, d_r, kind="recall")
        assert math.isclose(act_r, ref_r, rel_tol=1e-12, abs_tol=1e-12)


def test_holdout_ht_precision_recall_variance_exact_enumeration() -> None:
    """Exact enumeration over all prod_h C(N_h, n_h) = 900 stratified samples checks Precision & Recall Woodruff variances to 1e-12."""
    # Each unit is (tp, fp, fn) with mutually exclusive 0/1 flags
    strata: dict[int, list[tuple[int, int, int]]] = {
        0: [(0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 1), (0, 0, 1), (0, 1, 0)],  # N0=6, n0=2 -> 15
        1: [(1, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)],  # N1=5, n1=2 -> 10
        2: [(1, 0, 0), (1, 0, 0), (1, 0, 0), (0, 1, 0)],  # N2=4, n2=2 -> 6
    }
    pops = {b: float(len(u)) for b, u in strata.items()}
    true_tp = float(sum(u[0] for units in strata.values() for u in units))
    true_fp = float(sum(u[1] for units in strata.values() for u in units))
    true_fn = float(sum(u[2] for units in strata.values() for u in units))
    true_dp, true_dr = true_tp + true_fp, true_tp + true_fn
    true_p, true_r = true_tp / true_dp, true_tp / true_dr

    all_combos = list(itertools.product(*(itertools.combinations(strata[b], 2) for b in (0, 1, 2))))
    assert len(all_combos) == 900
    zp_hats, zr_hats, vp_true, vr_true = list[float](), list[float](), list[float](), list[float]()
    for s0, s1, s2 in all_combos:
        s_map = {0: list(s0), 1: list(s1), 2: list(s2)}
        counts = {
            b: [len(u), sum(x[0] for x in u), sum(x[1] for x in u), sum(x[2] for x in u)] for b, u in s_map.items()
        }
        tp_hat = sum((pops[b] / c[0]) * c[1] for b, c in counts.items())
        fp_hat = sum((pops[b] / c[0]) * c[2] for b, c in counts.items())
        fn_hat = sum((pops[b] / c[0]) * c[3] for b, c in counts.items())
        zp_hats.append((tp_hat - true_p * (tp_hat + fp_hat)) / true_dp)
        zr_hats.append((tp_hat - true_r * (tp_hat + fn_hat)) / true_dr)
        vp_true.append(ht_linearized_precision_variance(pops, counts, true_tp, true_fp))
        vr_true.append(ht_linearized_recall_variance(pops, counts, true_tp, true_fn))
        _check_pr_sample_exact_var(pops, s_map, counts)

    for z_vals, v_vals in ((zp_hats, vp_true), (zr_hats, vr_true)):
        mean_z = sum(z_vals) / len(z_vals)
        exact_var_z = sum((z - mean_z) ** 2 for z in z_vals) / len(z_vals)
        assert math.isclose(sum(v_vals) / len(v_vals), exact_var_z, rel_tol=1e-12, abs_tol=1e-12)

    assert ht_linearized_precision_variance(pops, {0: [2, 0, 0, 0]}, 0.0, 0.0) == 0.0
    assert ht_linearized_recall_variance(pops, {0: [2, 0, 0, 0]}, 0.0, 0.0) == 0.0
    census_rows = [
        {"band_id": 0, "clerical_match_score": 1.0, "match_weight": 3.0, "found_by_blocking_rules": True},
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": 3.0, "found_by_blocking_rules": True},
    ]
    p_c, r_c = compute_ht_precision_recall_ci95(census_rows, [2.0], 0.0)
    assert p_c == (0.5, 0.5, 0.0)
    assert r_c == (1.0, 1.0, 0.0)


def _mc_pr_dense_coverage(n_seeds: int) -> tuple[float, float]:
    spec = [(0, 800, 100, 24, -6.0), (1, 400, 80, 40, -2.0), (2, 300, 80, 210, 1.5), (3, 300, 80, 285, 6.0)]
    pops = [float(s[1]) for s in spec]
    pop_by_band = {b: [(1.0 if i < n_pos else 0.0, w) for i in range(n_pop)] for b, n_pop, _, n_pos, w in spec}
    true_tp = sum(1 for units in pop_by_band.values() for y, w in units if y >= 0.5 and w >= 0.0)
    true_fp = sum(1 for units in pop_by_band.values() for y, w in units if y < 0.5 and w >= 0.0)
    true_fn = sum(1 for units in pop_by_band.values() for y, w in units if y >= 0.5 and w < 0.0)
    true_p, true_r = true_tp / (true_tp + true_fp), true_tp / (true_tp + true_fn)

    p_cov, r_cov = 0, 0
    for sd in range(1, n_seeds + 1):
        rng = random.Random(2000 + sd)
        rows = [
            {"band_id": b, "clerical_match_score": y, "match_weight": w, "found_by_blocking_rules": True}
            for b, _, n_s, _, _ in spec
            for y, w in rng.sample(pop_by_band[b], n_s)
        ]
        p_ci, r_ci = compute_ht_precision_recall_ci95(rows, pops, 0.0)
        if p_ci is not None and p_ci[0] <= true_p <= p_ci[1]:
            p_cov += 1
        if r_ci is not None and r_ci[0] <= true_r <= r_ci[1]:
            r_cov += 1
    return p_cov / n_seeds, r_cov / n_seeds


def _mc_pr_rare_band0_coverage(n_seeds: int) -> tuple[float, float]:
    b0_pop = [(1.0 if i < 5 else 0.0, -6.0) for i in range(5000)]
    b3_pop = [(1.0 if i < 320 else 0.0, 6.0) for i in range(400)]
    true_p, true_r = 320.0 / 400.0, 320.0 / 325.0
    p_cov, r_cov, zero_hits = 0, 0, 0
    for sd in range(1, n_seeds + 1):
        rng = random.Random(3000 + sd)
        s0 = rng.sample(b0_pop, 100)
        s3 = rng.sample(b3_pop, 100)
        rows = [
            {"band_id": 0, "clerical_match_score": y, "match_weight": w, "found_by_blocking_rules": True} for y, w in s0
        ] + [
            {"band_id": 3, "clerical_match_score": y, "match_weight": w, "found_by_blocking_rules": True} for y, w in s3
        ]
        p_ci, r_ci = compute_ht_precision_recall_ci95(rows, [5000.0, 0.0, 0.0, 400.0], 0.0)
        p_ci_no_b0, _ = compute_ht_precision_recall_ci95(rows, [100.0, 0.0, 0.0, 400.0], 0.0)
        # Band-0 zero-hit Wendell-Schmee accounts for hidden FNs and must NOT widen Precision
        assert p_ci is not None
        assert p_ci_no_b0 is not None
        assert p_ci[2] <= p_ci_no_b0[2]
        assert p_ci[0] == pytest.approx(p_ci_no_b0[0], abs=1e-3)
        assert p_ci[1] == pytest.approx(p_ci_no_b0[1], abs=1e-3)
        if all(y == 0.0 for y, _ in s0):
            zero_hits += 1
            assert r_ci is not None
            assert r_ci[0] < 1.0
        if p_ci[0] <= true_p <= p_ci[1]:
            p_cov += 1
        if r_ci is not None and r_ci[0] <= true_r <= r_ci[1]:
            r_cov += 1
    assert zero_hits > n_seeds * 0.75
    return p_cov / n_seeds, r_cov / n_seeds


def test_holdout_ht_precision_recall_mc_coverage_dense_and_rare_band0() -> None:
    """200-seed Monte Carlo verifies Precision & Recall 95% CI coverage in dense and rare-event Band-0 regimes without widening Precision."""
    p_dense, r_dense = _mc_pr_dense_coverage(200)
    assert p_dense >= 0.89
    assert r_dense >= 0.89
    p_rare, r_rare = _mc_pr_rare_band0_coverage(200)
    assert p_rare >= 0.89
    assert r_rare >= 0.90


def test_recall_band0_clopper_pearson_with_fp_and_all_fp_strata() -> None:
    """Verify Recall Band-0 Clopper-Pearson triggers for [100, 0, 1, 0] (99 TN + 1 FP) and skips all-FP [100, 0, 100, 0] (0 TN)."""
    b3_rows = [
        {"band_id": 3, "clerical_match_score": 1.0, "match_weight": 6.0, "found_by_blocking_rules": True}
    ] * 80 + [{"band_id": 3, "clerical_match_score": 0.0, "match_weight": 6.0, "found_by_blocking_rules": True}] * 20
    # [100, 0, 1, 0]: 99 TNs + 1 FP + 0 TP + 0 FN in incomplete Band 0 -> triggers hidden-FN CP lower bound on Recall
    b0_tn_fp = [
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": -6.0, "found_by_blocking_rules": True}
    ] * 99 + [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": 1.0, "found_by_blocking_rules": True}]
    p_ci, r_ci = compute_ht_precision_recall_ci95(b0_tn_fp + b3_rows, [5000.0, 0.0, 0.0, 400.0], 0.0)
    assert p_ci is not None
    assert r_ci is not None
    # PR43-15: Exact Wendell-Schmee hypergeometric lower-tail (alpha/2=0.025) upper bound for N=5000, n=100 is 179.
    exp_lo = round(320.0 / (320.0 + 179.0), 4)
    assert r_ci[0] == pytest.approx(exp_lo, abs=1e-4)
    assert r_ci[1] == pytest.approx(1.0, abs=1e-4)

    # [100, 0, 100, 0]: 0 TNs, all 100 sampled pairs are FP -> no TN pool for hidden FNs, must NOT trigger CP
    b0_all_fp = [
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": 1.0, "found_by_blocking_rules": True}
    ] * 100
    _, r_ci_all_fp = compute_ht_precision_recall_ci95(b0_all_fp + b3_rows, [5000.0, 0.0, 0.0, 400.0], 0.0)
    assert r_ci_all_fp is None


def test_compute_ht_manski_f1_bounds_exact_arithmetic_and_invariants() -> None:
    """Verify Manski Unsure bounds: n_unsure==0 -> None, exact HT arithmetic, conservative missing/unblocked pred0, and lo <= f1_dec <= hi."""
    decided = [
        {"band_id": 0, "clerical_match_score": 0.0, "match_weight": -6.0, "found_by_blocking_rules": True},
        {"band_id": 0, "clerical_match_score": 1.0, "match_weight": -5.0, "found_by_blocking_rules": True},
        {"band_id": 1, "clerical_match_score": 1.0, "match_weight": 5.0, "found_by_blocking_rules": True},
        {"band_id": 1, "clerical_match_score": 0.0, "match_weight": 4.0, "found_by_blocking_rules": True},
    ]
    assert compute_ht_manski_f1_bounds(decided, [], [100.0, 50.0], 0.0) == (None, None)

    # Band 0: N0=100, n_dec=2 (1 TN, 1 FN), n_unsure=2 (1 pred0, 1 unblocked -> pred0) => w0 = 100/4 = 25
    # Band 1: N1=50,  n_dec=2 (1 TP, 1 FP), n_unsure=2 (1 pred1, 1 missing -> pred0)   => w1 = 50/4 = 12.5
    unsure = [
        {"band_id": 0, "match_weight": -4.0, "found_by_blocking_rules": True},
        {"band_id": 0, "match_weight": 9.0, "found_by_blocking_rules": False},
        {"band_id": 1, "match_weight": 6.0, "found_by_blocking_rules": True},
    ]
    lo, hi = compute_ht_manski_f1_bounds(decided, unsure, [100.0, 50.0], 0.0, missing_unsure_by_band={1: 1})
    assert lo is not None
    assert hi is not None
    tp_d, err_d, w_u1, w_u0 = 12.5, 25.0 + 12.5, 12.5, 50.0 + 12.5
    f1_dec = (2.0 * tp_d) / (2.0 * tp_d + err_d)
    assert math.isclose(lo, (2.0 * tp_d) / (2.0 * tp_d + err_d + w_u1 + w_u0), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(hi, (2.0 * (tp_d + w_u1)) / (2.0 * (tp_d + w_u1) + err_d), rel_tol=1e-12, abs_tol=1e-12)
    assert 0.0 <= lo <= f1_dec <= hi <= 1.0

    # Unstratified (empty band_populations -> w_i = 1.0)
    u_lo, u_hi = compute_ht_manski_f1_bounds(decided, [unsure[2]], [], 0.0)
    assert u_lo == pytest.approx(2.0 / 5.0, abs=1e-12)
    assert u_hi == pytest.approx(4.0 / 6.0, abs=1e-12)

    # Zero TP + zero pred1 unsure -> (0.0, 0.0)
    tn_only = [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": -6.0, "found_by_blocking_rules": True}]
    assert compute_ht_manski_f1_bounds(tn_only, [unsure[0]], [10.0], 0.0) == (0.0, 0.0)

    # Property check across random stratified decided + unsure outcomes
    @given(
        tp0=st.integers(0, 5),
        fp0=st.integers(0, 5),
        fn0=st.integers(0, 5),
        u1=st.integers(0, 5),
        u0=st.integers(0, 5),
        n_pop=st.integers(20, 200),
    )
    @settings(max_examples=capped_examples(40), deadline=None)
    def _prop(tp0: int, fp0: int, fn0: int, u1: int, u0: int, n_pop: int) -> None:
        if u1 + u0 == 0:
            return
        d_rows = (
            [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": 2.0, "found_by_blocking_rules": True}] * tp0
            + [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": 2.0, "found_by_blocking_rules": True}] * fp0
            + [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": -2.0, "found_by_blocking_rules": True}] * fn0
        )
        u_rows = [{"band_id": 0, "match_weight": 2.0, "found_by_blocking_rules": True}] * u1 + [
            {"band_id": 0, "match_weight": -2.0, "found_by_blocking_rules": True}
        ] * u0
        b_lo, b_hi = compute_ht_manski_f1_bounds(d_rows, u_rows, [float(n_pop)], 0.0)
        assert b_lo is not None
        assert b_hi is not None
        f1_d = (2.0 * tp0) / (2.0 * tp0 + fp0 + fn0) if (2 * tp0 + fp0 + fn0) > 0 else 0.0
        assert 0.0 <= b_lo <= f1_d + 1e-12
        assert f1_d - 1e-12 <= b_hi <= 1.0

    _prop()


def test_holdout_split_join_key_band0_and_multi_source_inference_edges() -> None:
    """Kill mutants in _holdout_endpoint_exprs, _holdout_norm_rel_sql, _band0_rel_sql, _sample_band0_count_and_rows, and _infer_holdout_multi_source."""
    # _holdout_endpoint_exprs default split_join_key=False and exact join_key_{side} match
    assert rev_mod._holdout_endpoint_exprs({"join_key_l": "join_key_l"}, "l", "unique_id", "'def'") == (
        "'def'",
        'CAST("join_key_l" AS VARCHAR)',
    )
    assert rev_mod._holdout_endpoint_exprs(
        {"unique_id_l": "unique_id_l"}, "l", "unique_id", "'def'", split_join_key=True
    ) == ("'def'", 'CAST("unique_id_l" AS VARCHAR)')
    assert rev_mod._holdout_endpoint_exprs({"aa_id_l": "aa_id_l"}, "l", "aa_id", "'def'", split_join_key=True) == (
        "'def'",
        'CAST("aa_id_l" AS VARCHAR)',
    )
    assert rev_mod._holdout_endpoint_exprs(
        {"join_key_l": "JOIN_KEY_L"}, "l", "unique_id", "'def'", split_join_key=True
    )[0].startswith("CASE WHEN STRPOS")

    # _sample_band0_count_and_rows boundary & None/negative fetchone guards
    class _FakeCon:
        def __init__(self, count_row: tuple[int, ...] | None) -> None:
            self._row = count_row
            self.calls = 0

        def execute(self, _sql: str) -> Any:
            self.calls += 1
            if self.calls > 1:
                raise AssertionError("should not sample band0 rows when cnt <= 0 or limit_k <= 0")
            return SimpleNamespace(fetchone=lambda: self._row)

    assert rev_mod._sample_band0_count_and_rows(_FakeCon(None), "SELECT 1", 5, 42, default_mw=-6.0) == (0, [])
    assert rev_mod._sample_band0_count_and_rows(_FakeCon((0,)), "SELECT 1", 5, 42, default_mw=-6.0) == (0, [])
    assert rev_mod._sample_band0_count_and_rows(_FakeCon((-1,)), "SELECT 1", 5, 42, default_mw=-6.0) == (-1, [])
    assert rev_mod._sample_band0_count_and_rows(_FakeCon((2,)), "SELECT 1", 0, 42, default_mw=-6.0) == (2, [])

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE b_one (unique_id_l INT, unique_id_r INT, match_weight DOUBLE); INSERT INTO b_one VALUES (1, 2, 9.0);"
        )
        cnt1, rows1 = rev_mod._sample_band0_count_and_rows(
            con,
            "SELECT 'def' AS canon_src_l, '1' AS uid_l, 'def' AS canon_src_r, '2' AS uid_r, NULL::DOUBLE AS match_weight, NULL::DOUBLE AS match_probability",
            1,
            42,
            default_mw=-6.0,
        )
        assert cnt1 == 1
        assert len(rows1) == 1

        # _holdout_norm_rel_sql and _band0_rel_sql defaults (split_join_key=False, with_scores=False)
        con.execute(
            "CREATE TABLE b_jk (join_key_l VARCHAR, join_key_r VARCHAR, match_weight DOUBLE); INSERT INTO b_jk VALUES ('src_a-__-1', 'src_b-__-2', 9.0);"
        )
        norm_sql, _ = rev_mod._holdout_norm_rel_sql(
            con, "b_jk", preferred_uid=None, default_source="def", pair_tbl=None, with_scores=False
        )
        assert con.execute(f"SELECT canon_src_l FROM ({norm_sql})").fetchone() == ("def",)
        con.execute(
            "CREATE TABLE q_empty_ho (canon_src_l VARCHAR, uid_l VARCHAR, canon_src_r VARCHAR, uid_r VARCHAR, pair_id UBIGINT);"
        )
        b0_sql = rev_mod._band0_rel_sql(
            con, "b_jk", norm_sql, "q_empty_ho", -4.0, preferred_uid=None, default_source="def", pair_tbl=None
        )
        b0_row = con.execute(f"SELECT canon_src_l, match_weight FROM ({b0_sql})").fetchone()
        assert b0_row == ("def", None)

        # _infer_holdout_multi_source branches (0, 1, 2 sources, blanks, lexicographic < and >)
        con.execute(
            "CREATE TABLE q_blank (canon_src_l VARCHAR, canon_src_r VARCHAR); INSERT INTO q_blank VALUES (NULL, '  ');"
        )
        assert rev_mod._infer_holdout_multi_source(con, "q_blank", True, "DEFAULT", None) is True
        assert rev_mod._infer_holdout_multi_source(con, "q_blank", True, "alpha", None) is False
        assert rev_mod._infer_holdout_multi_source(con, "q_blank", True, "zeta", None) is False
        con.execute(
            "CREATE TABLE q_one (canon_src_l VARCHAR, canon_src_r VARCHAR); INSERT INTO q_one VALUES ('bbb', 'bbb');"
        )
        assert rev_mod._infer_holdout_multi_source(con, "q_one", True, "BBB", None) is False
        assert rev_mod._infer_holdout_multi_source(con, "q_one", True, "aaa", None) is True
        assert rev_mod._infer_holdout_multi_source(con, "q_one", True, "ccc", None) is True
        con.execute(
            "CREATE TABLE q_two (canon_src_l VARCHAR, canon_src_r VARCHAR); INSERT INTO q_two VALUES ('aaa', 'bbb');"
        )
        assert rev_mod._infer_holdout_multi_source(con, "q_two", True, "aaa", None) is True
    finally:
        con.close()


def test_sample_holdout_bands_defaults_and_partial_source_col_guard() -> None:
    """Kill mutants in sample_holdout_bands defaults (n_per_band=250, seed=42) and partial source_dataset_l/r check."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE s_251 AS SELECT '1' AS unique_id_l, CAST(i + 1 AS VARCHAR) AS unique_id_r, 6.0::DOUBLE AS match_weight FROM range(1, 252) t(i); "
            "CREATE TABLE s_partial_src (source_dataset_l VARCHAR, unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO s_partial_src VALUES ('alpha', '1', '2', 5.0); "
            "CREATE TABLE b_partial_jk (join_key_l VARCHAR, join_key_r VARCHAR); "
            "INSERT INTO b_partial_jk VALUES ('src_a-__-10', 'src_b-__-20');"
        )
        res_def = sample_holdout_bands(con, None, "s_251")
        res_exp = sample_holdout_bands(con, None, "s_251", n_per_band=250, seed=42)
        assert res_def["n_sampled"][3] == 250
        assert res_def["record_ids"] == res_exp["record_ids"]

        res_part = sample_holdout_bands(con, "b_partial_jk", "s_partial_src", default_source="default")
        assert res_part["pairs"][0]["canon_src_l"] == "default"
    finally:
        con.close()


def test_precision_zero_fp_incomplete_tp_stratum_unaffected_by_band0_negatives() -> None:
    """Verify W3-S2-04: zero-FP incomplete TP stratum yields valid Precision CI while Band-0 all-negative TNs never widen Precision."""
    b0_neg = [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": -6.0, "found_by_blocking_rules": True}] * 100
    b3_tp_only = [
        {"band_id": 3, "clerical_match_score": 1.0, "match_weight": 6.0, "found_by_blocking_rules": True}
    ] * 100
    p_ci_big_b0, r_ci_big_b0 = compute_ht_precision_recall_ci95(b0_neg + b3_tp_only, [5000.0, 0.0, 0.0, 400.0], 0.0)
    p_ci_census_b0, _ = compute_ht_precision_recall_ci95(b0_neg + b3_tp_only, [100.0, 0.0, 0.0, 400.0], 0.0)
    assert p_ci_big_b0 is not None
    assert p_ci_big_b0 == p_ci_census_b0
    assert 0.90 < p_ci_big_b0[0] < 0.98
    assert p_ci_big_b0[1] == 1.0
    assert r_ci_big_b0 is not None
    assert r_ci_big_b0[0] < 1.0


def _seed_f110_project(store: ProjectStore) -> None:
    from datetime import UTC, datetime

    from fused_engine.storage.models import LabelSet, ModelVersion

    con = store.get_duckdb_connection()
    con.execute("CREATE TABLE norm_f110 (unique_id BIGINT, blk VARCHAR, surname VARCHAR)")
    con.execute(
        "INSERT INTO norm_f110 VALUES (1, 'k', 'Smith'), (2, 'k', 'Smith'), (3, 'k', 'Jones'), (4, 'k', 'Brown')"
    )
    cmp = {
        "output_column_name": "surname",
        "comparison_levels": [
            {"sql_condition": '"surname_l" IS NULL OR "surname_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"surname_l" = "surname_r"', "m_probability": 0.99, "u_probability": 0.01},
            {"sql_condition": "ELSE", "m_probability": 0.01, "u_probability": 0.99},
        ],
    }
    rules = ["l.blk = r.blk"]
    store.write_config(
        {
            "link_mode": "dedupe_only",
            "sources": [{"name": "f110", "norm_table": "norm_f110", "unique_id_col": "unique_id"}],
            "blocking": rules,
            "comparisons": [cmp],
            "seed": 42,
        }
    )
    mvc = {
        "link_type": "dedupe_only",
        "unique_id_column_name": "unique_id",
        "blocking_rules_to_generate_predictions": rules,
        "comparisons": [cmp],
        "probability_two_random_records_match": 0.5,
    }
    with store.get_sqlite_session() as s:
        s.add(ModelVersion(version="v1", kind="em", applied=True, threshold_weight=2.0, settings_json=mvc))
        s.add(LabelSet(id="ls_ho_f110", name="holdout", kind="holdout", created_at=datetime.now(UTC)))
        s.commit()


def test_f110_holdout_sampling_rejects_floored_scored_parquets_when_cutpoint_lower(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify F-110: scored Parquets floored at -4.0 are not silently reused when cutpoints[0] < -4.0."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import fused_engine.predict as pred_mod
    import fused_engine.training as tr_mod
    from fused_engine.api.deps import get_current_store, verify_token
    from fused_engine.api.routers.review_rounds import router as review_rounds_router
    from fused_engine.jobs.manager import job_manager

    with ProjectStore.open_project(tmp_path / "f110_floor", project_name="F110 Floor") as store:
        _seed_f110_project(store)
        con = store.get_duckdb_connection()
        _run_job(
            store,
            "j_f110_p1",
            "score_full",
            {"mode": "full", "model_version": "v1", "num_chunks": 1, "seed": 42},
            pred_mod.run_predict_job,
        )
        mv = store.get_active_or_latest_model("v1")
        _, bfiles, sfiles = tr_mod.discover_holdout_pair_files(con, store, mv, store.read_config())
        assert bfiles
        assert sfiles
        assert pred_mod.read_scored_floor(sfiles[0].parent) == pytest.approx(-4.0)
        assert pred_mod.scored_files_cover_cutpoint(sfiles, -4.0) is True
        assert pred_mod.scored_files_cover_cutpoint(sfiles, -8.0) is False

        app = FastAPI()
        app.include_router(review_rounds_router, prefix="/api/v1")
        app.dependency_overrides[get_current_store] = lambda: store
        app.dependency_overrides[verify_token] = lambda: "tok"
        queued_jobs: list[dict[str, Any]] = []

        def _fake_submit(**kw: Any) -> str:
            queued_jobs.append(kw)
            return "j_f110_queued"

        monkeypatch.setattr(job_manager, "submit_job", _fake_submit)
        client = TestClient(app)
        resp_q = client.post(
            "/api/v1/review/holdout-sample",
            json={"cutpoints": [-8.0, -2.0, 2.0], "n_per_band": 50, "force_resample": True},
        )
        assert resp_q.status_code == 200
        assert resp_q.json()["status"] == "queued"
        assert len(queued_jobs) == 1

        _run_job(
            store,
            "j_f110_ho",
            "benchmark",
            {"label_set_id": "ls_ho_f110", "cutpoints": [-8.0, -2.0, 2.0], "n_per_band": 50, "seed": 42},
            tr_mod.run_holdout_benchmark_job,
        )
        _, _, sfiles_after = tr_mod.discover_holdout_pair_files(con, store, mv, store.read_config())
        assert pred_mod.read_scored_floor(sfiles_after[0].parent) == pytest.approx(-8.0)
        with store.get_sqlite_session() as s:
            rr = (
                s.query(ReviewRound)
                .filter(ReviewRound.label_set_id == "ls_ho_f110")
                .order_by(ReviewRound.started_at.desc())
                .first()
            )
            assert rr is not None
            assert (rr.metrics_delta_json or {}).get("N_h") == [0, 5, 0, 1]

        resp_sync = client.post(
            "/api/v1/review/holdout-sample",
            json={"cutpoints": [-6.0, 0.0, 4.0], "n_per_band": 50, "force_resample": True},
        )
        assert resp_sync.status_code == 200
        assert resp_sync.json()["status"] == "ready"
        assert len(queued_jobs) == 1


@given(
    probs=st.lists(
        st.floats(min_value=0.01, max_value=0.99, allow_nan=False, allow_infinity=False), min_size=5, max_size=30
    ),
    thr=st.floats(min_value=0.1, max_value=0.9, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=capped_examples(40), deadline=None)
def test_oasis_parity_order_by_and_population_mismatch_hypothesis(probs: list[float], thr: float, seed: int) -> None:
    """Wave 2 Hypothesis: in-memory, chunked, and DuckDB OASIS estimators agree identically and order_by makes row_idx deterministic."""
    rng = random.Random(seed)
    n = len(probs)
    m = min(8, n)
    idxs = [rng.randrange(n) for _ in range(m)]
    ys = [1 if rng.random() < probs[i] else 0 for i in idxs]
    props = rev_mod.compute_oasis_f1_propensities(probs, threshold_p=thr, exploration_floor=0.15)
    s_probs = [props[i] for i in idxs]
    s_rows = [(probs[i], float(y), sp) for i, y, sp in zip(idxs, ys, s_probs, strict=True)]

    est_mem = rev_mod.estimate_active_inference_metrics(probs, idxs, ys, s_probs, threshold_p=thr)
    est_chk = rev_mod.estimate_active_inference_metrics_chunked(
        [probs[: n // 2], probs[n // 2 :]], s_rows, threshold_p=thr
    )
    con = duckdb.connect(":memory:")
    try:
        con.register("pop_tbl", pa.table({"id": list(range(n)), "match_probability": probs}))
        est_db = rev_mod.estimate_active_inference_metrics_duckdb(
            con, "SELECT match_probability FROM pop_tbl", s_rows, threshold_p=thr
        )
        # Reversed insertion order with explicit order_by yields identical row_idx -> propensity mapping
        con.register("pop_rev", pa.table({"id": list(reversed(range(n))), "match_probability": list(reversed(probs))}))
        t1, n1 = rev_mod.compute_oasis_f1_propensities_duckdb(
            con, "SELECT id, match_probability FROM pop_tbl", threshold_p=thr, order_by="id ASC"
        )
        t2, n2 = rev_mod.compute_oasis_f1_propensities_duckdb(
            con, "SELECT id, match_probability FROM pop_rev", threshold_p=thr, order_by="id ASC"
        )
        assert n1 == n2 == n
        r1 = con.execute(f"SELECT row_idx, propensity FROM {t1} ORDER BY row_idx").fetchall()
        r2 = con.execute(f"SELECT row_idx, propensity FROM {t2} ORDER BY row_idx").fetchall()
        assert [row[0] for row in r1] == [row[0] for row in r2] == list(range(n))
        assert [row[1] for row in r1] == pytest.approx([row[1] for row in r2], rel=1e-12, abs=1e-12)
        assert [row[1] for row in r1] == pytest.approx(props, rel=1e-9, abs=1e-9)
    finally:
        con.close()

    for key in ("tp", "fp", "fn", "total_matches", "precision", "recall", "f1"):
        assert est_mem[key] == pytest.approx(est_chk[key], rel=1e-9, abs=1e-9)
        assert est_mem[key] == pytest.approx(est_db[key], rel=1e-9, abs=1e-9)


def test_oasis_holdout_band0_absent_and_deterministic_error_tiebreaks() -> None:
    """Verify #35 #2 (Band-0 omitted from scored_src gives exact unbiased Recall/F1) and #6 #5/#6 tie-breakers & order_by validation."""
    import fused_engine.api.routers.dashboard_holdout_errors as dhe_mod
    import fused_engine.api.routers.dashboard_holdout_eval as eval_mod

    con = duckdb.connect(":memory:")
    try:
        # Exact #35 #2 live repro: N_0=50,000 omitted from scored_src, N_1=500 (100 FN), N_3=500 (480 TP, 20 FP)
        con.execute("CREATE TABLE scored_thresh (match_weight DOUBLE)")
        con.executemany("INSERT INTO scored_thresh VALUES (?)", [(-1.0,)] * 500 + [(5.0,)] * 500)
        decided = (
            [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": -5.0, "found_by_blocking_rules": True}] * 100
            + [{"band_id": 1, "clerical_match_score": 1.0, "match_weight": -1.0, "found_by_blocking_rules": True}] * 20
            + [{"band_id": 1, "clerical_match_score": 0.0, "match_weight": -1.0, "found_by_blocking_rules": True}] * 80
            + [{"band_id": 3, "clerical_match_score": 1.0, "match_weight": 5.0, "found_by_blocking_rules": True}] * 96
            + [{"band_id": 3, "clerical_match_score": 0.0, "match_weight": 5.0, "found_by_blocking_rules": True}] * 4
        )
        res = eval_mod.compute_oasis_holdout_metrics(
            con, decided, [50_000.0, 500.0, 0.0, 500.0], 0.0, scored_src='"scored_thresh"'
        )
        assert res["oasis_population_size"] == 51_000.0
        assert res["oasis_tp"] == pytest.approx(480.0, abs=1e-6)
        assert res["oasis_fp"] == pytest.approx(20.0, abs=1e-6)
        assert res["oasis_fn"] == pytest.approx(100.0, abs=1e-6)
        assert res["oasis_recall"] == pytest.approx(480.0 / 580.0, abs=1e-6)
        assert res["oasis_f1"] == pytest.approx(960.0 / 1080.0, abs=1e-6)

        # Invalid order_by rejected cleanly
        with pytest.raises(ValueError, match="order_by"):
            rev_mod.compute_oasis_f1_propensities_duckdb(
                con, "SELECT 0.5 AS match_probability", order_by="; DROP TABLE x"
            )
        with pytest.raises(ValueError, match="order_by"):
            rev_mod.compute_oasis_f1_propensities_duckdb(con, "SELECT 0.5 AS match_probability", order_by="   ")

        # Deterministic tie-breakers on equal |match_weight - threshold|
        tied_errs = [
            {"uid_l": "9", "uid_r": "10", "src_l": "a", "src_r": "a", "match_weight": 1.0, "truth_status": "FP"},
            {"uid_l": "1", "uid_r": "2", "src_l": "a", "src_r": "a", "match_weight": 1.0, "truth_status": "FP"},
            {"uid_l": "1", "uid_r": "1", "src_l": "a", "src_r": "a", "match_weight": 1.0, "truth_status": "FP"},
        ]
        p_fwd, _ = eval_mod._format_holdout_error_pairs(tied_errs, 0.0)
        p_rev, _ = eval_mod._format_holdout_error_pairs(list(reversed(tied_errs)), 0.0)
        assert [(p.left_id, p.right_id) for p in p_fwd] == [(p.left_id, p.right_id) for p in p_rev]
        assert [(p.left_id, p.right_id) for p in p_fwd] == [("1", "1"), ("1", "2"), ("10", "9")]

        con.execute("CREATE TABLE t_src (unique_id VARCHAR, truth_c VARCHAR)")
        con.executemany("INSERT INTO t_src VALUES (?, ?)", [("1", "c1"), ("2", "c2"), ("3", "c3"), ("4", "c4")])
        con.execute("CREATE TABLE sp_tie (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")
        con.executemany("INSERT INTO sp_tie VALUES (?, ?, ?)", [("3", "4", 1.0), ("1", "2", 1.0), ("2", "3", 1.0)])
        b_errs, total_b = dhe_mod.query_benchmark_errors(
            con, truth_tables=[("t_src", "unique_id", "truth_c")], threshold_w=0.0, scored_table="sp_tie"
        )
        assert total_b == 3
        assert [(p.left_id, p.right_id) for p in b_errs] == [("1", "2"), ("2", "3"), ("3", "4")]
    finally:
        con.close()


def _oasis_wr_draw_indices(rng: random.Random, weights: list[float], m: int) -> list[int]:
    cdf: list[float] = []
    acc = 0.0
    for w in weights:
        acc += w
        cdf.append(acc)
    out: list[int] = []
    for _ in range(m):
        u = rng.random() * acc
        lo, hi = 0, len(cdf) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < u:
                lo = mid + 1
            else:
                hi = mid
        out.append(lo)
    return out


def test_oasis_monte_carlo_unbiasedness_and_variance_reduction() -> None:
    """Commit-gate MC (R=300): OASIS is unbiased on TP/FN, lowers Var(F1) vs SRS, and holdout Band-0 omission stays unbiased."""
    import fused_engine.api.routers.dashboard_holdout_eval as eval_mod

    rng = random.Random(202606)
    n_pop, m_samp, r_reps = 500, 60, 300
    pop_probs = [0.02] * 300 + [0.35] * 80 + [0.65] * 60 + [0.97] * 60
    pop_ys = [1 if rng.random() < p else 0 for p in pop_probs]
    true_tp = float(sum(1 for p, y in zip(pop_probs, pop_ys, strict=True) if p >= 0.5 and y == 1))
    true_fn = float(sum(1 for p, y in zip(pop_probs, pop_ys, strict=True) if p < 0.5 and y == 1))
    q_oasis = rev_mod.compute_oasis_f1_propensities(pop_probs, threshold_p=0.5, exploration_floor=0.15)
    q_unif = [1.0 / n_pop] * n_pop

    tp_o, fn_o, f1_o, f1_s = [], [], [], []
    for _ in range(r_reps):
        idx_o = _oasis_wr_draw_indices(rng, q_oasis, m_samp)
        res_o = rev_mod.estimate_active_inference_metrics(
            pop_probs, idx_o, [pop_ys[i] for i in idx_o], [q_oasis[i] for i in idx_o], threshold_p=0.5
        )
        tp_o.append(res_o["tp"])
        fn_o.append(res_o["fn"])
        f1_o.append(res_o["f1"])

        idx_s = [rng.randrange(n_pop) for _ in range(m_samp)]
        res_s = rev_mod.estimate_active_inference_metrics(
            pop_probs, idx_s, [pop_ys[i] for i in idx_s], [q_unif[i] for i in idx_s], threshold_p=0.5
        )
        f1_s.append(res_s["f1"])

    mean_tp = sum(tp_o) / r_reps
    mean_fn = sum(fn_o) / r_reps
    se_tp = math.sqrt(sum((v - mean_tp) ** 2 for v in tp_o) / (r_reps * (r_reps - 1)))
    se_fn = math.sqrt(sum((v - mean_fn) ** 2 for v in fn_o) / (r_reps * (r_reps - 1)))
    assert abs(mean_tp - true_tp) <= 3.0 * se_tp
    assert abs(mean_fn - true_fn) <= 3.0 * se_fn
    var_o = sum((v - sum(f1_o) / r_reps) ** 2 for v in f1_o) / (r_reps - 1)
    var_s = sum((v - sum(f1_s) / r_reps) ** 2 for v in f1_s) / (r_reps - 1)
    assert var_o < var_s

    # Stratified holdout Band-0 omission unbiasedness (R=300)
    b0_pop = [(0.0, -5.0)] * 5000
    b1_pop = [(1.0 if i < 40 else 0.0, -1.0) for i in range(200)]
    b3_pop = [(1.0 if i < 180 else 0.0, 5.0) for i in range(200)]
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE sc_mc (match_weight DOUBLE)")
        con.executemany("INSERT INTO sc_mc VALUES (?)", [(-1.0,)] * 200 + [(5.0,)] * 200)
        ho_tps, ho_fns = [], []
        for _ in range(r_reps):
            rows = (
                [
                    {"band_id": 0, "clerical_match_score": y, "match_weight": w, "found_by_blocking_rules": True}
                    for y, w in rng.sample(b0_pop, 30)
                ]
                + [
                    {"band_id": 1, "clerical_match_score": y, "match_weight": w, "found_by_blocking_rules": True}
                    for y, w in rng.sample(b1_pop, 30)
                ]
                + [
                    {"band_id": 3, "clerical_match_score": y, "match_weight": w, "found_by_blocking_rules": True}
                    for y, w in rng.sample(b3_pop, 30)
                ]
            )
            m_ho = eval_mod.compute_oasis_holdout_metrics(
                con, rows, [5000.0, 200.0, 0.0, 200.0], 0.0, scored_src='"sc_mc"'
            )
            assert m_ho["oasis_population_size"] == 5400.0
            ho_tps.append(m_ho["oasis_tp"])
            ho_fns.append(m_ho["oasis_fn"])
        m_tp = sum(ho_tps) / r_reps
        m_fn = sum(ho_fns) / r_reps
        se_ho_tp = math.sqrt(sum((v - m_tp) ** 2 for v in ho_tps) / (r_reps * (r_reps - 1)))
        se_ho_fn = math.sqrt(sum((v - m_fn) ** 2 for v in ho_fns) / (r_reps * (r_reps - 1)))
        assert abs(m_tp - 180.0) <= 3.0 * se_ho_tp
        assert abs(m_fn - 40.0) <= 3.0 * se_ho_fn
    finally:
        con.close()


def test_oasis_holdout_metrics_strata_and_zero_denoms(t_store: ProjectStore) -> None:
    """Verify compute_oasis_holdout_metrics empty/unstratified boundary and zero-denominator branches."""
    from fused_engine.api.routers.dashboard_holdout_eval import compute_oasis_holdout_metrics

    con = t_store.get_duckdb_connection()
    assert compute_oasis_holdout_metrics(con, [], [], 0.0) == {}

    rows_mix = [
        {"band_id": 0, "clerical_match_score": 0.5, "match_weight": 0.0, "found_by_blocking_rules": True},
        {"band_id": 0, "clerical_match_score": 0.49, "match_weight": 0.0, "found_by_blocking_rules": True},
        {"band_id": 1, "clerical_match_score": 1.0, "match_weight": 5.0, "found_by_blocking_rules": False},
        {"band_id": 2, "clerical_match_score": 0.0, "match_weight": -2.0, "found_by_blocking_rules": True},
        {"band_id": 5, "clerical_match_score": 1.0, "match_weight": 2.0, "found_by_blocking_rules": True},
    ]
    res_unstrat = compute_oasis_holdout_metrics(con, rows_mix, [], -5.0, scored_src=None)
    assert res_unstrat == {
        "oasis_precision": pytest.approx(0.5),
        "oasis_recall": pytest.approx(2.0 / 3.0),
        "oasis_f1": pytest.approx(4.0 / 7.0),
        "oasis_tp": pytest.approx(2.0),
        "oasis_fp": pytest.approx(2.0),
        "oasis_fn": pytest.approx(1.0),
        "oasis_total_matches": pytest.approx(3.0),
        "oasis_sample_size": 5.0,
        "oasis_population_size": 5.0,
    }

    fn_only = [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": -3.0, "found_by_blocking_rules": True}]
    fp_only = [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": 3.0, "found_by_blocking_rules": True}]
    tn_only = [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": -3.0, "found_by_blocking_rules": True}]
    assert compute_oasis_holdout_metrics(con, fn_only, [10.0], 0.0)["oasis_precision"] == 0.0
    m_fp_only = compute_oasis_holdout_metrics(con, fp_only, [10.0], 0.0)
    assert m_fp_only["oasis_recall"] == 0.0
    assert m_fp_only["oasis_fp"] == pytest.approx(10.0)
    assert compute_oasis_holdout_metrics(con, tn_only, [10.0], 0.0)["oasis_f1"] == 0.0
    assert compute_oasis_holdout_metrics(con, fp_only, [0.0, 0.0], 0.0)["oasis_population_size"] == 1.0
    assert compute_oasis_holdout_metrics(con, fp_only, [-5.0, 0.0], 0.0)["oasis_population_size"] == 1.0
    assert compute_oasis_holdout_metrics(con, fp_only, [0.5, 0.0], 0.0)["oasis_population_size"] == 0.5
    assert compute_oasis_holdout_metrics(con, fp_only, [-5.0, 0.5, 10.0], 0.0)["oasis_population_size"] == 10.5
    tp_lt_fn = [
        {"band_id": 0, "clerical_match_score": 1.0, "match_weight": 3.0, "found_by_blocking_rules": True},
        *[{"band_id": 0, "clerical_match_score": 1.0, "match_weight": -3.0, "found_by_blocking_rules": True}] * 3,
    ]
    assert compute_oasis_holdout_metrics(con, tp_lt_fn, [4.0], 0.0)["oasis_recall"] == pytest.approx(0.25)


def test_oasis_holdout_metrics_covered_bands_suffix_and_mismatch(t_store: ProjectStore) -> None:
    """Verify _resolve_oasis_covered_bands handling of missing tables, NaN, suffix zero-pop middle, and mismatch."""
    from fused_engine.api.routers.dashboard_holdout_eval import compute_oasis_holdout_metrics

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE sc_noprob (id INT); INSERT INTO sc_noprob VALUES (1); "
        "CREATE TABLE sc_nan (match_probability DOUBLE); INSERT INTO sc_nan VALUES (NULL), (CAST('nan' AS DOUBLE)); "
        "CREATE TABLE sc_mp_sfx (match_probability DOUBLE); "
        "INSERT INTO sc_mp_sfx SELECT CASE WHEN i < 30 THEN 0.8 ELSE (32.0 / 33.0) END FROM range(60) t(i); "
        "CREATE TABLE sc_mp_full (match_probability DOUBLE); "
        "INSERT INTO sc_mp_full SELECT CASE WHEN i < 40 THEN (1.0 / 17.0) WHEN i < 70 THEN 0.8 ELSE (32.0 / 33.0) END FROM range(100) t(i);"
    )
    dec_sfx = (
        [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": -4.0, "found_by_blocking_rules": True}] * 4
        + [{"band_id": 2, "clerical_match_score": 1.0, "match_weight": 2.0, "found_by_blocking_rules": True}] * 3
        + [{"band_id": 3, "clerical_match_score": 1.0, "match_weight": 5.0, "found_by_blocking_rules": True}] * 3
    )
    pops_mid0 = [40.0, 0.0, 30.0, 30.0]
    m_missing = compute_oasis_holdout_metrics(con, dec_sfx, pops_mid0, 0.0, scored_src='"does_not_exist"')
    m_noprob = compute_oasis_holdout_metrics(con, dec_sfx, pops_mid0, 0.0, scored_src='"sc_noprob"')
    m_nan = compute_oasis_holdout_metrics(con, dec_sfx, pops_mid0, 0.0, scored_src='"sc_nan"')
    m_mismatch = compute_oasis_holdout_metrics(con, dec_sfx, [40.0, 0.0, 20.0, 20.0], 0.0, scored_src='"sc_mp_sfx"')
    assert m_missing == m_noprob == m_nan
    assert m_missing["oasis_tp"] == pytest.approx(60.0)
    assert m_mismatch["oasis_tp"] == pytest.approx(40.0)

    m_sfx = compute_oasis_holdout_metrics(con, dec_sfx, pops_mid0, 0.0, scored_src='"sc_mp_sfx"')
    m_full = compute_oasis_holdout_metrics(con, dec_sfx, pops_mid0, 0.0, scored_src='"sc_mp_full"')
    assert m_sfx["oasis_tp"] == pytest.approx(60.0)
    assert m_sfx["oasis_precision"] == pytest.approx(1.0)
    assert m_sfx["oasis_total_matches"] == pytest.approx(60.0)
    assert m_full["oasis_tp"] == pytest.approx(60.0)


def test_oasis_holdout_metrics_residuals_and_divergence(t_store: ProjectStore) -> None:
    """Verify negative OASIS residual clamps, >256 interning, fractional band_pop, and OASIS vs pure-HT divergence."""
    from fused_engine.api.routers.dashboard_holdout_eval import compute_oasis_holdout_metrics

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE sc_55 (match_probability DOUBLE); INSERT INTO sc_55 SELECT 0.9 FROM range(55) t(i); "
        "CREATE TABLE sc_61 (match_probability DOUBLE); INSERT INTO sc_61 SELECT 0.9 FROM range(61) t(i); "
        "CREATE TABLE sc_mp_sfx (match_probability DOUBLE); INSERT INTO sc_mp_sfx SELECT CASE WHEN i < 30 THEN 0.8 ELSE (32.0 / 33.0) END FROM range(60) t(i); "
        "CREATE TABLE sc_300 (match_probability DOUBLE); INSERT INTO sc_300 SELECT 0.9 FROM range(300) t(i); "
        "CREATE TABLE sc_neg1 (match_probability DOUBLE); INSERT INTO sc_neg1 VALUES (0.1), (0.1); "
        "CREATE TABLE sc_neg2 (match_probability DOUBLE); INSERT INTO sc_neg2 VALUES (0.9), (0.9); "
        "CREATE TABLE sc_neg3 (match_probability DOUBLE); INSERT INTO sc_neg3 VALUES (0.6), (0.6); "
        "CREATE TABLE sc_zero (match_probability DOUBLE); INSERT INTO sc_zero VALUES (0.0); "
        "CREATE TABLE sc_div (match_probability DOUBLE); "
        "INSERT INTO sc_div SELECT CASE WHEN i < 9 THEN 0.95 ELSE 0.55 END FROM range(10) t(i); "
        "CREATE TABLE sc_one (match_probability DOUBLE); INSERT INTO sc_one VALUES (0.9);"
    )
    dec_b1 = [{"band_id": 1, "clerical_match_score": 1.0, "match_weight": 3.0, "found_by_blocking_rules": True}]
    assert compute_oasis_holdout_metrics(con, dec_b1, [40.0, -5.0, 60.0], 0.0, scored_src='"sc_55"')["oasis_tp"] == 1.0
    # PR43-14: covered band 2 has 0 decided labels -> refuses silent plug-in retention, falls back to pure HT on band 1
    assert compute_oasis_holdout_metrics(con, dec_b1, [40.0, 0.0, 60.0], 0.0, scored_src='"sc_mp_sfx"')[
        "oasis_tp"
    ] == pytest.approx(1.0)
    m_frac_b = compute_oasis_holdout_metrics(con, dec_b1, [40.0, 0.8, 60.0], 0.0, scored_src='"sc_61"')
    assert m_frac_b["oasis_tp"] == pytest.approx(1.0)
    # PR43-14: scored_src p=0.9 mismatches linker p=0.5 on all-negative labels -> falls back to pure HT (0.0 TP)
    dec_300 = [{"band_id": 0, "clerical_match_score": 0.0, "match_weight": 0.0, "found_by_blocking_rules": True}]
    assert compute_oasis_holdout_metrics(con, dec_300, [300.0], 0.0, scored_src='"sc_300"')[
        "oasis_tp"
    ] == pytest.approx(0.0)
    m_neg1 = compute_oasis_holdout_metrics(
        con,
        [
            {
                "band_id": 0,
                "clerical_match_score": 0.0,
                "match_weight": math.log2(0.1 / 0.9),
                "found_by_blocking_rules": True,
            }
        ],
        [2.0],
        0.0,
        scored_src='"sc_neg1"',
    )
    assert m_neg1["oasis_fn"] == 0.0
    assert m_neg1["oasis_total_matches"] == 0.0
    m_neg2 = compute_oasis_holdout_metrics(
        con,
        [
            {
                "band_id": 0,
                "clerical_match_score": 1.0,
                "match_weight": math.log2(0.9 / 0.1),
                "found_by_blocking_rules": True,
            }
        ],
        [2.0],
        0.0,
        scored_src='"sc_neg2"',
    )
    assert m_neg2["oasis_fp"] == 0.0
    m_neg3 = compute_oasis_holdout_metrics(
        con,
        [
            {
                "band_id": 0,
                "clerical_match_score": 0.0,
                "match_weight": math.log2(0.6 / 0.4),
                "found_by_blocking_rules": True,
            }
        ],
        [2.0],
        0.0,
        scored_src='"sc_neg3"',
    )
    assert m_neg3["oasis_tp"] == 0.0
    assert m_neg3["oasis_total_matches"] == 0.0
    m_f1_le1 = compute_oasis_holdout_metrics(
        con,
        [{"band_id": 0, "clerical_match_score": 1.0, "match_weight": 1.0, "found_by_blocking_rules": True}],
        [1.0],
        0.0,
        scored_src='"sc_zero"',
    )
    assert m_f1_le1["oasis_f1"] == pytest.approx(1.0)

    # Consistent OASIS sample drawn from sc_div (0.95 & 0.55) vs pure HT
    dec_div = [
        {
            "band_id": 0,
            "clerical_match_score": 0.0,
            "match_weight": math.log2(0.55 / 0.45),
            "found_by_blocking_rules": True,
        },
        {
            "band_id": 0,
            "clerical_match_score": 1.0,
            "match_weight": math.log2(0.95 / 0.05),
            "found_by_blocking_rules": True,
        },
    ]
    m_div_o = compute_oasis_holdout_metrics(con, dec_div, [10.0], 0.0, scored_src='"sc_div"')
    m_div_ht = compute_oasis_holdout_metrics(con, dec_div, [10.0], 0.0, scored_src=None)
    assert m_div_o["oasis_tp"] == pytest.approx(6.6)
    assert m_div_o["oasis_fp"] == pytest.approx(3.4)
    assert m_div_o["oasis_precision"] == pytest.approx(0.66)
    assert m_div_ht["oasis_tp"] == pytest.approx(5.0)
    assert m_div_ht["oasis_fp"] == pytest.approx(5.0)
    dec_one = [
        {
            "band_id": 0,
            "clerical_match_score": 0.0,
            "match_weight": math.log2(0.9 / 0.1),
            "found_by_blocking_rules": True,
        }
    ]
    m_one = compute_oasis_holdout_metrics(con, dec_one, [1.0], 0.0, scored_src='"sc_one"')
    assert m_one["oasis_tp"] == pytest.approx(0.0)
    assert m_one["oasis_precision"] == pytest.approx(0.0)
    assert compute_oasis_holdout_metrics(con, dec_one, [1.0], 0.0, scored_src='"no_such"')["oasis_tp"] == 0.0


def test_holdout_eval_pool_exclusion_fallback_and_error_tiebreaks(t_store: ProjectStore) -> None:
    """Verify _find_oasis_scored_src pool exclusion/fallback and compute_holdout_evaluation error tie-breaks + 100 cap."""
    from fused_engine.api.routers.dashboard_holdout_context import HoldoutEvalContext
    from fused_engine.api.routers.dashboard_holdout_eval import compute_holdout_evaluation

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_s1 (unique_id VARCHAR, fn VARCHAR); CREATE TABLE src_s2 (unique_id VARCHAR, fn VARCHAR);"
    )
    con.execute(
        "INSERT INTO src_s1 VALUES ('0', 'Ada'), ('1', 'Ada'), ('9', 'Bob'); INSERT INTO src_s2 VALUES ('0', 'Ada'), ('1', 'Ada'), ('9', 'Bob');"
    )
    err_pool_dir = t_store.pairs_dir / ("a" * 16) / "pool"
    err_pool_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["s1", "s1"],
                "unique_id_l": ["0", "1"],
                "source_dataset_r": ["s2", "s2"],
                "unique_id_r": ["0", "1"],
                "match_weight": [0.0, 0.0],
                "match_probability": [0.95, 0.95],
            }
        ),
        err_pool_dir / "review_pool_v1.parquet",
    )
    t_store.write_config(
        {**t_store.read_config(), "link_mode": "link_and_dedupe", "sources": [{"name": "s1"}, {"name": "s2"}]}
    )
    pool_ctx = HoldoutEvalContext(
        label_set_id="ls_pool",
        round_id="rr_pool",
        rows=[("0", "0", 0.0, "s1", "s2")],
        unsure_rows=[],
        n_unsure=0,
        cutpoints=[-4.0, 0.0, 4.0],
        band_populations=[2.0, 0.0, 0.0, 0.0],
        pair_band_ci={"s1:::0:::s2:::0": 0},
    )
    mv_v1_stub = ModelVersion(version="v1", kind="em", blocking_hash="a" * 16, settings_json={})
    # Pool-only must NOT be picked by _find_oasis_scored_src (include_pool=False) -> pure HT oasis_tp == 0.0
    assert compute_holdout_evaluation(con, t_store, mv_v1_stub, t_store.read_config(), pool_ctx)[1]["oasis_tp"] == 0.0

    # Parquet for v2 only: mv="v1" (fallback_any=False) must NOT use v2 -> 0.0; mv=None (fallback_any=True) DOES -> 0.9
    v2_sdir = t_store.pairs_dir / ("a" * 16) / "scored" / "v2"
    v2_sdir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "source_dataset_l": ["s1", "s1"],
                "unique_id_l": ["0", "1"],
                "source_dataset_r": ["s2", "s2"],
                "unique_id_r": ["0", "1"],
                "match_weight": [math.log2(0.95 / 0.05), math.log2(0.95 / 0.05)],
                "match_probability": [0.95, 0.95],
            }
        ),
        v2_sdir / "scored_part_1.parquet",
    )
    _, m_mv1, _, _ = compute_holdout_evaluation(con, t_store, mv_v1_stub, t_store.read_config(), pool_ctx)
    assert m_mv1["oasis_tp"] == 0.0
    _, m_mv_none, _, _ = compute_holdout_evaluation(con, t_store, None, t_store.read_config(), pool_ctx)
    assert m_mv_none["oasis_tp"] == pytest.approx(0.0)
    assert m_mv_none["oasis_population_size"] == pytest.approx(2.0)
    (v2_sdir / "scored_part_1.parquet").unlink()

    # Scored table with 105 FP errors including exact tie-breaks on uid_l, uid_r, src_l, src_r, and uid="0"
    sp_rows: list[tuple[str, str, str, str, float]] = [
        ("s2", "0", "s2", "0", 1.0),
        ("s1", "0", "s2", "0", 1.0),
        ("s1", "0", "s1", "0", 1.0),
        ("s1", "0", "s2", "1", 1.0),
        ("s1", "1", "s2", "0", 1.0),
        ("s1", "9", "s2", "9", -0.5),
    ] + [("s1", f"k{i:03d}", "s2", f"m{i:03d}", 5.0 + i * 0.01) for i in range(100)]
    con.execute(
        "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, unique_id_l VARCHAR, source_dataset_r VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)"
    )
    con.executemany("INSERT INTO scored_pairs VALUES (?, ?, ?, ?, ?)", sp_rows)

    ho_rows = [(ul, ur, 1.0 if mw < 0 else 0.0, sl, sr) for sl, ul, sr, ur, mw in sp_rows]
    pb_map = {f"{sl}:::{ul}:::{sr}:::{ur}": 0 for sl, ul, sr, ur, _ in sp_rows}
    ho_ctx = HoldoutEvalContext(
        label_set_id="ls_ho_tie",
        round_id="rr_ho_tie",
        rows=ho_rows,
        unsure_rows=[],
        n_unsure=0,
        cutpoints=[-4.0, 0.0, 4.0],
        band_populations=[float(len(sp_rows)), 0.0, 0.0, 0.0],
        pair_band_ci=pb_map,
    )
    _, ho_metrics, ho_errs, ho_total = compute_holdout_evaluation(
        con, t_store, None, t_store.read_config(), ho_ctx, threshold_w=0.0, include_errors=True
    )
    assert ho_total == 106
    assert len(ho_errs) == 100
    assert [(e.src_l, e.left_id, e.src_r, e.right_id) for e in ho_errs[:6]] == [
        ("s1", "9", "s2", "9"),
        ("s1", "0", "s1", "0"),
        ("s1", "0", "s2", "0"),
        ("s2", "0", "s2", "0"),
        ("s1", "0", "s2", "1"),
        ("s1", "1", "s2", "0"),
    ]
    assert ho_metrics["oasis_population_size"] == float(len(sp_rows))

    # Non-zero threshold_w=2.0 and source_dataset_l/r Linker path (src_l/r absent) tie-break verification
    tw_rows = [("s1", "0", "s2", "0", 1.5), ("s1", "9", "s2", "9", -1.0)]
    tw_ctx = HoldoutEvalContext(
        label_set_id="ls_tw",
        round_id="rr_tw",
        rows=[(ul, ur, 1.0, sl, sr) for sl, ul, sr, ur, _ in tw_rows],
        unsure_rows=[],
        n_unsure=0,
        cutpoints=[-4.0, 0.0, 4.0],
        band_populations=[2.0, 0.0, 0.0, 0.0],
        pair_band_ci={f"{sl}:::{ul}:::{sr}:::{ur}": 0 for sl, ul, sr, ur, _ in tw_rows},
    )
    _, _, tw_errs, _ = compute_holdout_evaluation(
        con, t_store, None, t_store.read_config(), tw_ctx, threshold_w=2.0, include_errors=True
    )
    assert [(e.left_id, e.right_id) for e in tw_errs] == [("0", "0"), ("9", "9")]

    # Linker scoring path populates source_dataset_l/r (without src_l/r) to kill _err_row_sort_key or->and mutants
    fn_trained = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    mv_linker = ModelVersion(
        version="v_lnk",
        kind="em",
        blocking_hash="a" * 16,
        settings_json={
            "link_type": "link_and_dedupe",
            "unique_id_column_name": "unique_id",
            "probability_two_random_records_match": 0.5,
            "blocking_rules_to_generate_predictions": ['l."fn" = r."fn"'],
            "comparisons": [fn_trained],
        },
    )
    lnk_rows = [("0", "1", 0.0, "s2", "s2"), ("0", "1", 0.0, "s1", "s2"), ("0", "1", 0.0, "s1", "s1")]
    lnk_ctx = HoldoutEvalContext(
        label_set_id="ls_lnk",
        round_id="rr_lnk",
        rows=lnk_rows,
        unsure_rows=[],
        n_unsure=0,
        cutpoints=[-4.0, 0.0, 4.0],
        band_populations=[3.0, 0.0, 0.0, 0.0],
        pair_band_ci={f"{sl}:::{ul}:::{sr}:::{ur}": 0 for ul, ur, _, sl, sr in lnk_rows},
    )
    _, _, lnk_errs, _ = compute_holdout_evaluation(
        con, t_store, mv_linker, t_store.read_config(), lnk_ctx, threshold_w=-10.0, include_errors=True
    )
    assert [(e.src_l, e.src_r) for e in lnk_errs] == [("s1", "s1"), ("s1", "s2"), ("s2", "s2")]


@pytest.mark.parametrize(
    ("cutpoints", "n_per_band", "match"),
    [
        ((-4.0, 0.0), 5, "Expected exactly 3 cutpoints"),
        ((-4.0, 0.0, 2.0, 4.0), 5, "Expected exactly 3 cutpoints"),
        ((0.0, -1.0, 2.0), 5, "strictly ascending"),
        ((0.0, 2.0, 1.0), 5, "strictly ascending"),
        ((0.0, 0.0, 2.0), 5, "strictly ascending"),
        ((0.0, 2.0, 2.0), 5, "strictly ascending"),
        ((0.0, float("nan"), 2.0), 5, "finite floats"),
        ((-4.0, 0.0, 4.0), 0, "positive"),
        ((-4.0, 0.0, 4.0), -3, "positive"),
    ],
)
def test_holdout_validation_cutpoints_and_n_per_band(cutpoints: tuple[float, ...], n_per_band: int, match: str) -> None:
    """Verify exact cutpoint count/monotonicity/finiteness and positive n_per_band validation."""
    con = duckdb.connect(":memory:")
    try:
        con.execute("CREATE TABLE s_v (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)")
        with pytest.raises(ValueError, match=match):
            sample_holdout_bands(con, None, "s_v", cutpoints=cutpoints, n_per_band=n_per_band)
    finally:
        con.close()


def test_holdout_band_shuffle_seed_sql_order_and_probability_preservation() -> None:
    """Verify exact seed+band+1 shuffling, SQL seed+band sampling, default_mw=c0-2, and explicit match_probability."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE b_full (unique_id_l VARCHAR, unique_id_r VARCHAR); "
            "CREATE TABLE s_full (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE);"
        )
        b_rows: list[tuple[str, str]] = []
        s_rows: list[tuple[str, str, float, float]] = []
        for idx in range(18):
            b_rows.extend(
                [
                    (f"a{idx:02d}", f"b{idx:02d}"),
                    (f"c{idx:02d}", f"d{idx:02d}"),
                    (f"e{idx:02d}", f"f{idx:02d}"),
                    (f"g{idx:02d}", f"h{idx:02d}"),
                ]
            )
            s_rows.extend(
                [
                    (f"c{idx:02d}", f"d{idx:02d}", -2.0, 0.21),
                    (f"e{idx:02d}", f"f{idx:02d}", 1.5, 0.73),
                    (f"g{idx:02d}", f"h{idx:02d}", 6.0, 0.1234),
                ]
            )
        con.executemany("INSERT INTO b_full VALUES (?, ?)", b_rows)
        con.executemany("INSERT INTO s_full VALUES (?, ?, ?, ?)", s_rows)

        seed, c0 = 3, -3.5
        res_all = sample_holdout_bands(con, "b_full", "s_full", cutpoints=(c0, 0.0, 4.0), n_per_band=25, seed=seed)
        assert res_all["N_h"] == [18, 18, 18, 18]
        assert res_all["band0_truncated"] is False
        b0_pairs = [p for p in res_all["pairs"] if p["band"] == 0]
        assert all(p["match_weight"] == pytest.approx(c0 - 2.0) for p in b0_pairs)
        assert all(p["match_probability"] == pytest.approx(su.match_weight_to_probability(c0 - 2.0)) for p in b0_pairs)
        assert all(p["match_probability"] == pytest.approx(0.1234) for p in res_all["pairs"] if p["band"] == 3)

        for band in (0, 1, 2, 3):
            got_keys = [p["pair_key"] for p in res_all["pairs"] if p["band"] == band]
            expected = sorted(got_keys, key=lambda pk: tuple(pk.split(":::")))
            random.Random(seed + band + 1).shuffle(expected)
            assert got_keys == expected

        res_sub = sample_holdout_bands(con, "b_full", "s_full", cutpoints=(c0, 0.0, 4.0), n_per_band=5, seed=seed)
        for band in (0, 1, 2, 3):
            pool_keys = sorted(p["pair_key"] for p in res_all["pairs"] if p["band"] == band)
            top5 = con.execute(
                "SELECT k FROM UNNEST($ks) t(k) ORDER BY hash(hash($st, 'default', split_part(k,':::',2), 'default', split_part(k,':::',4))) ASC, k ASC LIMIT 5",
                {"ks": pool_keys, "st": seed + band},
            ).fetchall()
            exp_sub = sorted(r[0] for r in top5)
            random.Random(seed + band + 1).shuffle(exp_sub)
            assert [p["pair_key"] for p in res_sub["pairs"] if p["band"] == band] == exp_sub
    finally:
        con.close()


def test_holdout_band0_truncation_flags_and_warning(caplog: pytest.LogCaptureFixture) -> None:
    """Verify band0_truncated flags and warning emission across blocked_src=None/[]/non-empty and n_h[0]=0/>0."""
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE b_t (unique_id_l VARCHAR, unique_id_r VARCHAR); "
            "INSERT INTO b_t VALUES ('1', '2'); "
            "CREATE TABLE s_t (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO s_t VALUES ('1', '2', 5.0);"
        )
        caplog.set_level(logging.WARNING)
        res_empty_b = sample_holdout_bands(con, [], "s_t", cutpoints=(-4.0, 0.0, 4.0), n_per_band=5, seed=3)
        assert res_empty_b["band0_truncated"] is True
        assert any("Band 0 is truncated" in rec.message for rec in caplog.records)

        caplog.clear()
        res_has_b_zero = sample_holdout_bands(con, "b_t", "s_t", cutpoints=(-4.0, 0.0, 4.0), n_per_band=5, seed=3)
        assert res_has_b_zero["N_h"][0] == 0
        assert res_has_b_zero["band0_truncated"] is False
        assert not caplog.records

        con.execute("INSERT INTO s_t VALUES ('3', '4', -8.0)")
        caplog.clear()
        res_none_non_trunc = sample_holdout_bands(con, None, "s_t", cutpoints=(-4.0, 0.0, 4.0), n_per_band=5, seed=3)
        assert res_none_non_trunc["N_h"][0] == 1
        assert res_none_non_trunc["band0_truncated"] is False
        assert not caplog.records
    finally:
        con.close()


def test_holdout_band0_truncation_single_file_list_and_materialize_defaults(tmp_path: Path) -> None:
    """Verify single-element blocked_src list band0_truncated=False and materialize_holdout_candidates defaults/top_k."""
    con = duckdb.connect(":memory:")
    try:
        b_pq = tmp_path / "b_single.parquet"
        pq.write_table(pa.table({"unique_id_l": ["1"], "unique_id_r": ["2"]}), b_pq)
        con.execute(
            "CREATE TABLE s_one (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE, match_probability DOUBLE); "
            "INSERT INTO s_one VALUES ('1', '2', 5.0, 0.95)"
        )
        res = sample_holdout_bands(con, [b_pq], "s_one", cutpoints=(-4.0, 0.0, 4.0), n_per_band=5, seed=7)
        assert res["N_h"][0] == 0
        assert res["band0_truncated"] is False

        pairs: list[dict[str, Any]] = [
            {"canon_src_l": "default", "uid_l": "a1", "canon_src_r": "default", "uid_r": f"r{i:02d}"} for i in range(50)
        ]
        pairs[0]["match_weight"] = -999_999_999.5
        pairs[0]["match_probability"] = 0.002
        out_pq = tmp_path / "ho_cands_50.parquet"
        materialize_holdout_candidates(con, pairs, out_pq, preferred_uid="rec_id")
        tbl = pq.read_table(out_pq)
        assert tbl.num_rows == 50
        assert "rec_id_l" in tbl.column_names
        assert "rec_id_r" in tbl.column_names
        rows = con.execute(
            f"SELECT unique_id_r, match_weight, match_probability FROM read_parquet('{out_pq.as_posix()}') ORDER BY unique_id_r"
        ).fetchall()
        assert rows[0] == ("r00", pytest.approx(-999_999_999.5), pytest.approx(0.002))
        assert rows[1] == ("r01", pytest.approx(-6.0), pytest.approx(0.01))
    finally:
        con.close()


def test_holdout_eval_error_formatting_extraction_and_unsure_bands() -> None:
    """Kill mutants in _canon_error_pair, _err_row_sort_key, _format_holdout_error_pairs, _extract_error_rows_from_scored, and _expected_unsure_by_band."""
    import fused_engine.api.routers.dashboard_holdout_eval as eval_mod

    pair = eval_mod._canon_error_pair("2", "1", "s1", "s1", 1.23456, is_fn=False)
    assert pair.match_weight == 1.2346
    assert (pair.left_id, pair.right_id) == ("1", "2")

    err_rows = [
        {"uid_l": "1", "uid_r": "2", "src_l": "a", "src_r": "b", "match_weight": 0.2, "truth_status": "FA"},
        {
            "uid_l": "1",
            "uid_r": "2",
            "source_dataset_l": "a",
            "source_dataset_r": "b",
            "match_weight": 0.0,
            "truth_status": "FP",
        },
        {
            "uid_l": "1",
            "uid_r": "2",
            "source_dataset_l": "a",
            "source_dataset_r": "a",
            "match_weight": 0.0,
            "truth_status": "FP",
        },
    ]
    formatted, total = eval_mod._format_holdout_error_pairs(err_rows, 0.0)
    assert total == 3
    assert [(e.src_l, e.src_r, e.match_weight, e.error_type) for e in formatted] == [
        ("a", "a", 0.0, "false_positive"),
        ("a", "b", 0.0, "false_positive"),
        ("a", "b", 0.2, "false_positive"),
    ]

    scored = [
        {"uid_l": "1", "uid_r": "2", "clerical_match_score": 0.0, "match_weight": 1.0},
        {"uid_l": "3", "uid_r": "4", "clerical_match_score": 0.5, "match_weight": 0.0, "found_by_blocking_rules": True},
        {"uid_l": "5", "uid_r": "6", "clerical_match_score": 0.0, "match_weight": 0.0, "found_by_blocking_rules": True},
        {
            "uid_l": "7",
            "uid_r": "8",
            "clerical_match_score": 0.5,
            "match_weight": -0.5,
            "found_by_blocking_rules": True,
        },
        {
            "uid_l": "9",
            "uid_r": "10",
            "clerical_match_score": 1.0,
            "match_weight": 0.0,
            "found_by_blocking_rules": True,
        },
        {
            "uid_l": "11",
            "uid_r": "12",
            "clerical_match_score": 1.0,
            "match_weight": 5.0,
            "found_by_blocking_rules": False,
        },
    ]
    extracted = eval_mod._extract_error_rows_from_scored(scored[:4], 0.0) + eval_mod._extract_error_rows_from_scored(
        scored[4:], 0.5
    )
    assert [(r["uid_l"], r["truth_status"], r["match_weight"]) for r in extracted] == [
        ("1", "FP", 1.0),
        ("5", "FP", 0.0),
        ("7", "FN", -0.5),
        ("9", "FN", 0.0),
        ("11", "FN", -999.0),
    ]

    uns_ctx = HoldoutEvalContext(
        label_set_id="ls_u",
        round_id="rr_u",
        cutpoints=[-4.0, 0.0, 4.0],
        band_populations=[10.0, 10.0],
        pair_band_ci={"a:::1:::a:::2": 0, "a:::3:::a:::4": 1},
        rows=[],
        unsure_rows=[("1", "2", "a", "a"), ("3", "4", "a", "a"), ("9", "10", "a", "a")],
    )
    assert eval_mod._expected_unsure_by_band(uns_ctx, "a") == {0: 2, 1: 1}


def test_holdout_eval_known_truth_errors_and_rethrow_guards() -> None:
    """Cover and kill mutants in is_holdout_band_error, raise_known_truth_error, and _rethrow_if_holdout_band_error."""
    import fused_engine.api.routers.dashboard_holdout_eval as eval_mod

    for code, msg in (
        ("TRUTH_CLUSTER_EXPLOSION", "TRUTH_CLUSTER_EXPLOSION: too large"),
        ("BCUBED_INVALID_UIDS", "BCUBED_INVALID_UIDS: null uid"),
        ("HOLDOUT_INVALID_BANDS", "HOLDOUT_INVALID_BANDS: bad"),
        ("HOLDOUT_INVALID_BANDS", "holdout missing band_id"),
        ("HOLDOUT_INVALID_BANDS", "holdout non-positive population"),
    ):
        with pytest.raises(FuseProblemError) as ei:
            eval_mod.raise_known_truth_error(ValueError(msg))
        assert ei.value.status_code == 422
        assert ei.value.code == code

    for benign in ("unrelated", "holdout other error", "missing band_id"):
        assert eval_mod.is_holdout_band_error(ValueError(benign)) is False
        eval_mod.raise_known_truth_error(ValueError(benign))

    eval_mod._rethrow_if_holdout_band_error(RuntimeError("HOLDOUT_INVALID_BANDS"))
    with pytest.raises(ValueError, match="HOLDOUT_INVALID_BANDS"):
        eval_mod._rethrow_if_holdout_band_error(ValueError("HOLDOUT_INVALID_BANDS"))


def test_holdout_eval_empty_fallback_cache_eviction_and_interrupt(t_store: ProjectStore) -> None:
    """Kill mutants in _eval_from_scored_holdout_rows, _evaluate_holdout_via_scored, and compute_holdout_evaluation."""
    import fused_engine.api.routers.dashboard_holdout_context as ctx_mod
    import fused_engine.api.routers.dashboard_holdout_eval as eval_mod

    con = t_store.get_duckdb_connection()
    empty_ctx = HoldoutEvalContext("ls_e", "rr_e", [-4.0, 0.0, 4.0], [10.0], {}, rows=[])
    assert eval_mod.compute_holdout_evaluation(con, t_store, None, {}, empty_ctx, threshold_w=1.5) == (
        [],
        {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "f0_5": 0.0,
            "f2": 0.0,
            "mcc": 0.0,
            "pr_auc": 0.0,
            "max_f1": 0.0,
            "optimal_threshold_weight": 1.5,
        },
        [],
        0,
    )
    assert (
        eval_mod._eval_from_scored_holdout_rows(
            con, [{"clerical_match_score": 1.5, "match_weight": 1.0, "band_id": 0}], [10.0], 0.0, True
        )[3]
        == 0
    )

    mixed_sc: list[dict[str, Any]] = [
        {"clerical_match_score": 1.0, "match_weight": 2.0, "band_id": 0, "found_by_blocking_rules": True},
        {"clerical_match_score": 0.0, "match_weight": 2.0, "band_id": 0, "found_by_blocking_rules": True},
        {"clerical_match_score": None, "match_weight": 2.0, "band_id": 0, "found_by_blocking_rules": True},
        {"clerical_match_score": -1.0, "match_weight": 2.0, "band_id": 0, "found_by_blocking_rules": True},
    ]
    recs, m_default, errs_off, tot_off = eval_mod._eval_from_scored_holdout_rows(con, mixed_sc, [10.0], 0.0, False)
    assert recs
    assert errs_off == []
    assert tot_off == 0
    assert "f1_manski_lower" not in m_default
    _, m_with_uns, _, _ = eval_mod._eval_from_scored_holdout_rows(con, mixed_sc, [10.0], 0.0, False, n_unsure=2)
    assert m_with_uns["f1_manski_lower"] == pytest.approx(0.4)
    with patch(
        "fused_engine.api.routers.dashboard_holdout_eval.compute_horvitz_thompson_truth_space_from_scored",
        return_value=[],
    ):
        assert eval_mod._eval_from_scored_holdout_rows(con, mixed_sc, [10.0], 0.0, True)[2:] == ([], 0)

    con.execute(
        "CREATE TABLE src_ev (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_ev VALUES ('1', 'Ada'), ('2', 'Ada')"
    )
    t_store.write_config({"link_mode": "dedupe_only", "sources": [{"name": "ev"}], "active_blocking_hash": "bh_1"})
    no_src_ctx = HoldoutEvalContext("ls_ns", "rr_ns", [-4.0, 0.0, 4.0], [], {}, rows=[("1", "2", 1.0, "ev", "ev")])
    assert eval_mod.compute_holdout_evaluation(con, t_store, None, t_store.read_config(), no_src_ctx)[0] == []

    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1','2',2.0)"
    )
    bad_band_ctx = HoldoutEvalContext(
        "ls_bb", "rr_bb", [-4.0, 0.0, 4.0], [10.0], {}, rows=[("1", "2", 1.0, "ev", "ev")]
    )
    with pytest.raises(ValueError, match="HOLDOUT_INVALID_BANDS"):
        eval_mod._evaluate_holdout_via_scored(con, t_store, None, t_store.read_config(), bad_band_ctx, "ev", 0.0, False)
    unstrat_ctx = HoldoutEvalContext(
        "ls_us", "rr_us", [-4.0, 0.0, 4.0], [], {"ev:::1:::ev:::2": 0}, rows=[("1", "2", 1.0, "ev", "ev")]
    )
    _, m_unstrat, _, _ = eval_mod._evaluate_holdout_via_scored(
        con, t_store, None, t_store.read_config(), unstrat_ctx, "ev", 0.0, False
    )
    assert "f1_ci95" not in m_unstrat

    fn_cmp = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    mv = ModelVersion(
        version="v1",
        kind="em",
        settings_json={
            "link_type": "dedupe_only",
            "unique_id_column_name": "unique_id",
            "blocking_rules_to_generate_predictions": ['l."fn" = r."fn"'],
            "comparisons": [fn_cmp],
        },
    )
    saved_cache = dict(ctx_mod._HOLDOUT_SCORED_CACHE)
    try:
        with ctx_mod._HOLDOUT_CACHE_LOCK:
            ctx_mod._HOLDOUT_SCORED_CACHE.clear()
            for i in range(15):
                ctx_mod._HOLDOUT_SCORED_CACHE[("dummy", i)] = []
        ho_1 = HoldoutEvalContext("ls_c1", "rr_c1", [-4.0, 0.0, 4.0], [], {}, rows=[("1", "2", 1.0, "ev", "ev")])
        eval_mod.compute_holdout_evaluation(con, t_store, mv, t_store.read_config(), ho_1)
        assert len(ctx_mod._HOLDOUT_SCORED_CACHE) == 16
        ho_2 = HoldoutEvalContext("ls_c2", "rr_c2", [-4.0, 0.0, 4.0], [], {}, rows=[("1", "2", 0.0, "ev", "ev")])
        eval_mod.compute_holdout_evaluation(con, t_store, mv, t_store.read_config(), ho_2)
        assert len(ctx_mod._HOLDOUT_SCORED_CACHE) == 16
        assert ("dummy", 0) not in ctx_mod._HOLDOUT_SCORED_CACHE

        ho_int = HoldoutEvalContext("ls_int", "rr_int", [-4.0, 0.0, 4.0], [], {}, rows=[("1", "2", 0.5, "ev", "ev")])
        with (
            patch(
                "fused_engine.api.routers.dashboard_holdout_eval.score_holdout_labels_with_linker",
                side_effect=duckdb.InterruptException("stop"),
            ),
            pytest.raises(duckdb.InterruptException),
        ):
            eval_mod.compute_holdout_evaluation(con, t_store, mv, t_store.read_config(), ho_int)
    finally:
        with ctx_mod._HOLDOUT_CACHE_LOCK:
            ctx_mod._HOLDOUT_SCORED_CACHE.clear()
            ctx_mod._HOLDOUT_SCORED_CACHE.update(saved_cache)


def test_linker_scoring_sql_builders_and_band_lookup() -> None:
    """Kill mutants in linker_scoring SQL builders, _side_band_candidates, and _lookup_holdout_band."""
    import fused_engine.api.routers.dashboard_holdout_eval.linker_scoring as ls_mod

    assert ls_mod._holdout_band_col_sql("mw", (-4.0, 0.0, 4.0), True) == "l.band_id"
    assert "CASE WHEN l.band_id >= 0" in ls_mod._holdout_band_col_sql("mw", (-4.0, 0.0, 4.0), False)

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE sc_l_only (source_dataset_l VARCHAR, unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)"
        )
        con.execute("INSERT INTO sc_l_only VALUES ('s1', '1', '2', 2.0)")
        con.execute(
            "CREATE TABLE lbl_in (_lbl_id INT, uid_l VARCHAR, uid_r VARCHAR, src_l VARCHAR, src_r VARCHAR, clerical_match_score DOUBLE, band_id INT)"
        )
        con.execute("INSERT INTO lbl_in VALUES (0, '1', '2', 's1', 's1', 1.0, -1)")
        sql_def = ls_mod._build_scored_labels_join_sql(con, '"sc_l_only"', "lbl_in", None)
        assert "band_id" not in sql_def
        assert con.sql(sql_def).to_arrow_table().to_pylist() == [
            {"clerical_match_score": 1.0, "found_by_blocking_rules": True, "match_weight": 2.0}
        ]
        sql_ids = ls_mod._build_scored_labels_join_sql(con, '"sc_l_only"', "lbl_in", None, include_ids=True)
        assert set(con.sql(sql_ids).to_arrow_table().column_names) >= {"uid_l", "uid_r", "src_l", "src_r"}
        sql_strict = ls_mod._build_scored_labels_join_sql(
            con, '"sc_l_only"', "lbl_in", None, include_band=True, cutpoints=(-4.0, 0.0, 4.0), strict_bands=True
        )
        assert con.sql(sql_strict).to_arrow_table().to_pylist()[0]["band_id"] == -1
        sql_rebin = ls_mod._build_scored_labels_join_sql(
            con, '"sc_l_only"', "lbl_in", None, include_band=True, cutpoints=(-4.0, 0.0, 4.0), strict_bands=False
        )
        assert con.sql(sql_rebin).to_arrow_table().to_pylist()[0]["band_id"] == 2
    finally:
        con.close()

    assert ls_mod._side_band_candidates("", "1", None)[0] == ["default", "src_default", "norm_default"]
    assert "id:1" in ls_mod._side_band_candidates("s1", "s1:id:1", None)[1]
    assert "99" in ls_mod._side_band_candidates("s1", "norm_src_s1:99", None)[1]
    assert "99" not in ls_mod._side_band_candidates("s1", "acct:99", None)[1]
    assert ls_mod._lookup_holdout_band({}, "s1", "1", "s1", "2", "s1") == -1
    assert ls_mod._lookup_holdout_band({"1:2": 3}, "s1", "1", "s1", "2", None) == -1
    assert ls_mod._lookup_holdout_band({"s1:::1:::s1:::2": 2}, "s1", "9", "s1", "8", "s1") == -1


def test_linker_scoring_alias_map_and_normalization() -> None:
    """Kill mutants in _build_source_alias_map, _normalize_holdout_side, and _register_holdout_arrow_table."""
    import fused_engine.api.routers.dashboard_holdout_eval.linker_scoring as ls_mod

    assert ls_mod._build_source_alias_map({}) == {}
    am_one = ls_mod._build_source_alias_map({"SrcA": "norm_srca"})
    assert am_one["default"] == "SrcA"
    assert am_one[""] == "SrcA"
    am_two = ls_mod._build_source_alias_map({"SrcA": "norm_tbla", "SrcB": "norm_tblb"})
    assert "default" not in am_two
    assert "" not in am_two

    assert ls_mod._normalize_holdout_side("1", "src_srca", {"srca": "SrcA"}, "fb") == ("1", "SrcA")
    assert ls_mod._normalize_holdout_side("1", "", {}, "") == ("1", "default")
    assert ls_mod._normalize_holdout_side("1", "custom", {}, "") == ("1", "custom")
    assert ls_mod._normalize_holdout_side("SrcA:x:y", "SrcA", am_two, "") == ("x:y", "SrcA")
    non_int_src = "src" + "".join(["x"])
    assert ls_mod._normalize_holdout_side(f"{non_int_src}:42", "", {}, "SrcX") == ("42", "SrcX")
    assert ls_mod._normalize_holdout_side("aaaa:42", "", {}, "SrcX") == ("aaaa:42", "SrcX")
    assert ls_mod._normalize_holdout_side("zzzz:42", "", {}, "SrcX") == ("zzzz:42", "SrcX")
    assert ls_mod._normalize_holdout_side("norm_src_srca:42", "SrcA", {"srca": "SrcA"}, "") == ("42", "SrcA")

    con = duckdb.connect(":memory:")
    try:
        ctx_2 = HoldoutEvalContext("ls2", "rr2", [-4.0, 0.0, 4.0], [], {}, rows=[("1", "2", 1.0, "unknown", "unknown")])
        t2, _ = ls_mod._register_holdout_arrow_table(con, ctx_2, {"a": "tbl_a", "b": "tbl_b"}, "unique_id", None)
        assert con.execute(f"SELECT source_dataset_l, source_dataset_r FROM {t2}").fetchone() == ("default", "default")
        t1, _ = ls_mod._register_holdout_arrow_table(con, ctx_2, {"only": "tbl_a"}, "unique_id", "only")
        assert con.execute(f"SELECT source_dataset_l, source_dataset_r FROM {t1}").fetchone() == ("only", "only")
    finally:
        con.close()


def test_linker_scoring_3source_memory_cleanup_and_cache_keys(tmp_path: Path) -> None:
    """Kill mutants in _holdout_linker_and_labels (3-source, :memory:, cleanup, tf_sdfs) and _holdout_cache_key."""
    import fused_engine.api.routers.dashboard_holdout_eval.linker_scoring as ls_mod

    fn_cmp = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    settings_3 = {
        "link_type": "link_only",
        "blocking_rules_to_generate_predictions": ['l."fn" = r."fn"'],
        "comparisons": [fn_cmp],
    }
    mem_store = ProjectStore.open_project(":memory:", project_name="mem_ls")
    con = mem_store.get_duckdb_connection()
    for sname in ("sa", "sb", "sc"):
        con.execute(
            f"CREATE TABLE src_{sname} (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_{sname} VALUES ('1', 'Ada')"
        )
    cfg = {"link_mode": "link_only", "sources": [{"name": "sa"}, {"name": "sb"}, {"name": "sc"}]}
    in_tbls = {"sa": "src_sa", "sb": "src_sb", "sc": "src_sc"}
    ho_ctx = HoldoutEvalContext("ls3", "rr3", [-4.0, 0.0, 4.0], [], {}, rows=[("1", "1", 1.0, "sa", "sc")])

    def _enter_and_fail() -> None:
        with ls_mod._holdout_linker_and_labels(con, mem_store, settings_3, cfg, in_tbls, ho_ctx, None) as (
            linker,
            lbl_tbl,
        ):
            assert set(linker._input_tables_dict.keys()) == {"sa", "sb", "sc"}
            assert con.execute(f"SELECT COUNT(*) FROM {lbl_tbl}").fetchone() == (1,)
            raise RuntimeError("boom_cleanup")

    import importlib

    from fused_engine.splink_layer.predict import create_splink_linker

    sc_mod: Any = importlib.import_module("fused_engine.splink_layer._compat")

    with (
        patch(
            "fused_engine.api.routers.dashboard_holdout_eval.linker_scoring.create_splink_linker",
            wraps=create_splink_linker,
        ) as spy_lnk,
        patch(
            "fused_engine.api.routers.dashboard_holdout_eval.linker_scoring._sc.drop_sdfs", wraps=sc_mod.drop_sdfs
        ) as spy_drop,
        patch(
            "fused_engine.api.routers.dashboard_holdout_eval.linker_scoring.materialize_tf_tables",
            return_value=["fake_tf_sdf"],
        ) as spy_tf,
        pytest.raises(RuntimeError, match="boom_cleanup"),
    ):
        _enter_and_fail()
    assert spy_lnk.call_args.kwargs["validate_settings"] is False
    assert Path(spy_lnk.call_args.kwargs["temp_dir"]).name != "temp"
    assert spy_tf.call_args.kwargs["cache_dir"] is None
    assert any(c.kwargs.get("force") is True and "fake_tf_sdf" in c.args for c in spy_drop.call_args_list)
    assert any(c.kwargs.get("force") is True and "evict_linker" in c.kwargs for c in spy_drop.call_args_list)
    assert (
        con.execute("SELECT view_name FROM duckdb_views() WHERE temporary AND view_name LIKE '_fuse_ho_%'").fetchall()
        == []
    )
    mem_store.close()

    with ProjectStore.open_project(tmp_path / "disk_k1") as d1, ProjectStore.open_project(tmp_path / "disk_k2") as d2:
        mv = ModelVersion(version="v1", kind="em", settings_json={})
        c_no_rid = HoldoutEvalContext(None, "ls_a", [-4.0, 0.0, 4.0], [], {}, rows=[])
        c_with_rid = HoldoutEvalContext("rr_a", "ls_a", [-4.0, 0.0, 4.0], [], {}, rows=[])
        k1 = ls_mod._holdout_cache_key(d1, mv, {"a": 1, "b": 2}, {"sa": "src_sa"}, "dedupe_only", c_no_rid)
        k1_perm = ls_mod._holdout_cache_key(d1, mv, {"b": 2, "a": 1}, {"sa": "src_sa"}, "dedupe_only", c_no_rid)
        assert k1 == k1_perm
        assert k1 != ls_mod._holdout_cache_key(d2, mv, {"a": 1, "b": 2}, {"sa": "src_sa"}, "dedupe_only", c_no_rid)
        assert k1 != ls_mod._holdout_cache_key(d1, None, {"a": 1, "b": 2}, {"sa": "src_sa"}, "dedupe_only", c_no_rid)
        assert k1 != ls_mod._holdout_cache_key(d1, mv, {"a": 1, "b": 2}, {"sa": "src_sa"}, "dedupe_only", c_with_rid)


def test_clerical_sqlite_lsid_fallback_zero_and_errors_branches(t_store: ProjectStore) -> None:
    """Kill mutants and cover missing branches in clerical.py SQLite helpers and dashboard_holdout_errors.py."""
    import fused_engine.api.routers.dashboard_holdout_errors as err_mod
    import fused_engine.api.routers.dashboard_holdout_eval.clerical as cl_mod

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE sp_err (source_dataset_l VARCHAR, source_dataset_r VARCHAR, unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE)"
    )
    con.execute("INSERT INTO sp_err VALUES ('a', 'a', '1', '2', 1.0)")
    assert err_mod._scored_needs_source_join(con, "sp_err", []) is False
    assert err_mod._is_dedupe_only_cfg(None, 0) is False

    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1', '5', 2.0)"
    )
    with t_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_app", name="Applied", kind="human"))
        s.add(LabelSet(id="ls_mv", name="MV", kind="human"))
        s.add(ModelVersion(version="v1", kind="em", label_set_id="ls_app", applied=True))
        s.flush()
        s.add(
            Label(
                label_set_id="ls_app",
                uid_l="1",
                src_l="default",
                uid_r="5",
                src_r="default",
                clerical_match_score=0.0,
                reviewer="u",
                queue_source="uncertainty",
            )
        )
        s.commit()

        assert cl_mod._effective_clerical_lsid(s, None, "ls_arg") == "ls_arg"
        assert (
            cl_mod._effective_clerical_lsid(s, ModelVersion(version="v2", kind="em", label_set_id="ls_mv"), None)
            == "ls_mv"
        )
        assert cl_mod._effective_clerical_lsid(s, None, None) == "ls_app"

        with cl_mod.sqlite_labels_predictions_sql(con, s, require_positive=True) as sql_pos:
            assert sql_pos is None
        with cl_mod.sqlite_labels_predictions_sql(con, s) as sql_all:
            assert sql_all is not None

        assert cl_mod.compute_metrics_from_sqlite_labels(con, s, 1.25) == {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "f0_5": 0.0,
            "f2": 0.0,
            "mcc": 0.0,
            "pr_auc": 0.0,
            "max_f1": 0.0,
            "optimal_threshold_weight": 1.25,
        }
        s.add(
            Label(
                label_set_id="ls_app",
                uid_l="1",
                src_l="default",
                uid_r="5",
                src_r="default",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="uncertainty",
            )
        )
        s.commit()
        with patch(
            "fused_engine.api.routers.dashboard_holdout_eval.clerical.compute_splink_truth_space_from_scored",
            side_effect=RuntimeError("boom"),
        ):
            assert cl_mod.compute_metrics_from_sqlite_labels(con, s, 0.5)["precision"] == 0.0
        assert cl_mod.truth_space_from_scored_rows(con, []) == []
        with cl_mod.sqlite_labels_predictions_sql(con, s, label_set_id="ls_empty") as sql_emp:
            assert sql_emp is None


def _seed_clerical_store(t_store: ProjectStore) -> tuple[Any, ModelVersion, dict[str, Any]]:
    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_cl (unique_id VARCHAR, fn VARCHAR); INSERT INTO src_cl VALUES ('1', 'Ada'), ('5', 'Ada')"
    )
    con.execute(
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); INSERT INTO scored_pairs VALUES ('1', '5', 2.0)"
    )
    fn_cmp = {
        "output_column_name": "fn",
        "comparison_levels": [
            {"sql_condition": '"fn_l" IS NULL OR "fn_r" IS NULL', "is_null_level": True},
            {"sql_condition": '"fn_l" = "fn_r"', "m_probability": 0.9, "u_probability": 0.1},
            {"sql_condition": "ELSE", "m_probability": 0.1, "u_probability": 0.9},
        ],
    }
    mv = ModelVersion(
        version="v1",
        kind="em",
        label_set_id="ls_cl",
        applied=True,
        settings_json={
            "link_type": "dedupe_only",
            "unique_id_column_name": "unique_id",
            "blocking_rules_to_generate_predictions": ['l."fn" = r."fn"'],
            "comparisons": [fn_cmp],
        },
    )
    with t_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_cl", name="CL", kind="human"))
        s.add(mv)
        s.flush()
        s.add(
            Label(
                label_set_id="ls_cl",
                uid_l="1",
                src_l="cl",
                uid_r="5",
                src_r="cl",
                clerical_match_score=0.0,
                reviewer="u",
                queue_source="unc",
            )
        )
        s.commit()
    return con, mv, {"link_mode": "dedupe_only", "sources": [{"name": "cl"}]}


def test_clerical_unfloored_linker_guards_and_cache_eviction(t_store: ProjectStore) -> None:
    """Kill mutants and cover missing lines in clerical.py unfloored guards, caching, and eviction."""
    import fused_engine.api.routers.dashboard_holdout_context as ctx_mod
    import fused_engine.api.routers.dashboard_holdout_eval.clerical as cl_mod

    con, mv, cfg = _seed_clerical_store(t_store)
    saved_cache = dict(ctx_mod._HOLDOUT_SCORED_CACHE)
    try:
        with t_store.get_sqlite_session() as s:
            assert cl_mod.score_clerical_labels_unfloored(con, t_store, s, mv, {}, "ls_cl", require_positive=True) == []
            assert cl_mod.evaluate_clerical_kpis(con, t_store, s, mv, cfg, "v1", "ls_cl", 0.0, None) == {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "f0_5": 0.0,
                "f2": 0.0,
                "mcc": 0.0,
                "pr_auc": 0.0,
                "max_f1": 0.0,
                "optimal_threshold_weight": 0.0,
            }
            mv_nocmp = ModelVersion(version="v_nocmp", kind="em", settings_json={})
            assert cl_mod.score_clerical_labels_unfloored(con, t_store, s, mv_nocmp, cfg, "ls_cl") is None
            con_empty = duckdb.connect(":memory:")
            try:
                assert cl_mod.score_clerical_labels_unfloored(con_empty, t_store, s, mv, {}, "ls_cl") is None
            finally:
                con_empty.close()
            assert len(cl_mod.score_clerical_labels_unfloored(con, t_store, s, mv, cfg, None) or []) == 1

            s.add(
                Label(
                    label_set_id="ls_cl",
                    uid_l="1",
                    src_l="cl",
                    uid_r="5",
                    src_r="cl",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="unc",
                )
            )
            s.commit()
            with ctx_mod._HOLDOUT_CACHE_LOCK:
                ctx_mod._HOLDOUT_SCORED_CACHE.clear()
                for i in range(15):
                    ctx_mod._HOLDOUT_SCORED_CACHE[("cl_dummy", i)] = []
            from fused_engine.splink_layer.training import score_holdout_labels_with_linker

            with patch(
                "fused_engine.api.routers.dashboard_holdout_eval.score_holdout_labels_with_linker",
                wraps=score_holdout_labels_with_linker,
                create=True,
            ) as spy_s:
                res1 = cl_mod.score_clerical_labels_unfloored(con, t_store, s, mv, cfg, "ls_cl")
                res2 = cl_mod.score_clerical_labels_unfloored(con, t_store, s, mv, cfg, "ls_cl")
                assert spy_s.call_count == 1
                assert res1 == res2
                assert len(ctx_mod._HOLDOUT_SCORED_CACHE) == 16
                mv_db = s.get(ModelVersion, "v1")
                assert mv_db is not None
                mv_db.label_set_id = None
                s.commit()
                cl_mod.score_clerical_labels_unfloored(con, t_store, s, mv_db, cfg, None)
                assert len(ctx_mod._HOLDOUT_SCORED_CACHE) == 16
                assert ("cl_dummy", 0) not in ctx_mod._HOLDOUT_SCORED_CACHE
    finally:
        with ctx_mod._HOLDOUT_CACHE_LOCK:
            ctx_mod._HOLDOUT_SCORED_CACHE.clear()
            ctx_mod._HOLDOUT_SCORED_CACHE.update(saved_cache)


def test_clerical_unfloored_error_paths_and_kpis_fallback(t_store: ProjectStore) -> None:
    """Kill mutants in clerical.py error handlers, empty score fallback, and evaluate_clerical_kpis fallback_any."""
    import fused_engine.api.routers.dashboard_holdout_context as ctx_mod
    import fused_engine.api.routers.dashboard_holdout_eval.clerical as cl_mod

    con, mv, cfg = _seed_clerical_store(t_store)
    saved_cache = dict(ctx_mod._HOLDOUT_SCORED_CACHE)
    try:
        with ctx_mod._HOLDOUT_CACHE_LOCK:
            ctx_mod._HOLDOUT_SCORED_CACHE.clear()
        with t_store.get_sqlite_session() as s:
            s.add(
                Label(
                    label_set_id="ls_cl",
                    uid_l="1",
                    src_l="cl",
                    uid_r="5",
                    src_r="cl",
                    clerical_match_score=1.0,
                    reviewer="u",
                    queue_source="unc",
                )
            )
            s.commit()
            with patch(
                "fused_engine.api.routers.dashboard_holdout_eval.score_holdout_labels_with_linker",
                return_value=[],
                create=True,
            ):
                assert cl_mod.score_clerical_labels_unfloored(con, t_store, s, mv, cfg, "ls_cl") is None
            with patch(
                "fused_engine.api.routers.dashboard_holdout_eval.score_holdout_labels_with_linker",
                side_effect=ValueError("fail"),
                create=True,
            ):
                assert cl_mod.score_clerical_labels_unfloored(con, t_store, s, mv, cfg, "ls_cl") is None
            with (
                patch(
                    "fused_engine.api.routers.dashboard_holdout_eval.score_holdout_labels_with_linker",
                    side_effect=duckdb.InterruptException("stop"),
                    create=True,
                ),
                pytest.raises(duckdb.InterruptException),
            ):
                cl_mod.score_clerical_labels_unfloored(con, t_store, s, mv, cfg, "ls_cl")

            pq_dir = t_store.pairs_dir / ("b" * 16) / "scored" / "v2"
            pq_dir.mkdir(parents=True, exist_ok=True)
            pq.write_table(
                pa.table({"unique_id_l": ["1"], "unique_id_r": ["5"], "match_weight": [2.0]}), pq_dir / "s.parquet"
            )
            con.execute("DROP TABLE scored_pairs")
            t_store.write_config({**cfg, "active_blocking_hash": "b" * 16})
            assert (
                cl_mod.evaluate_clerical_kpis(con, t_store, s, None, t_store.read_config(), "v1", "ls_cl", 0.0, None)
                is None
            )
            fb_kpis = cl_mod.evaluate_clerical_kpis(
                con, t_store, s, None, t_store.read_config(), None, "ls_cl", 0.0, None
            )
            assert fb_kpis is not None
            assert fb_kpis["precision"] == pytest.approx(1.0)
    finally:
        with ctx_mod._HOLDOUT_CACHE_LOCK:
            ctx_mod._HOLDOUT_SCORED_CACHE.clear()
            ctx_mod._HOLDOUT_SCORED_CACHE.update(saved_cache)


def test_cfg_truth_link_type_fallbacks_and_edge_cases() -> None:
    """Kill mutants in cfg_truth_link_type fallback chain, keyword-only guard, and boundary clamping."""
    import fused_engine.api.routers.dashboard_holdout_errors as err_mod

    con = duckdb.connect(":memory:")
    try:
        assert err_mod.cfg_truth_link_type(con, None) is None
        assert err_mod.cfg_truth_link_type(con, {"sources": [{"name": "a"}, {"name": "b"}]}) is None
        assert err_mod.cfg_truth_link_type(con, {"link_mode": "link_only"}) == "link_only"
        assert err_mod.cfg_truth_link_type(con, cfg={"link_mode": "link_only"}, fallback_tables=1) == "dedupe_only"
        assert (
            err_mod.cfg_truth_link_type(
                con, {"link_mode": "link_only", "sources": [{"name": "a"}, {"name": "b"}]}, fallback_tables=1
            )
            == "link_only"
        )
        con.execute("CREATE TABLE src_a (unique_id VARCHAR); CREATE TABLE src_b (unique_id VARCHAR);")
        assert err_mod.cfg_truth_link_type(con, {"link_mode": "link_only"}, fallback_tables=1) == "link_only"
    finally:
        con.close()


def test_query_benchmark_errors_source_join_and_dedupe_scoping() -> None:
    """Kill mutants in query_benchmark_errors threshold default, source-join gating, and dedupe_only scoping."""
    import fused_engine.api.routers.dashboard_holdout_errors as err_mod

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE src_a (unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO src_a VALUES ('1', 'c1'), ('2', 'c1'), ('3', 'c2'), ('4', 'c3'); "
            "CREATE TABLE src_b (unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO src_b VALUES ('2', 'c1'); "
            "CREATE TABLE scored_pairs (source_dataset_l VARCHAR, source_dataset_r VARCHAR, unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO scored_pairs VALUES ('', '', '1', '2', -0.5), ('', '', '3', '4', 0.5);"
        )
        errs_def, tot_def = err_mod.query_benchmark_errors(con, [("src_a", "unique_id", "cluster")])
        assert tot_def == 2
        assert {(e.left_id, e.right_id) for e in errs_def} == {("1", "2"), ("3", "4")}

        errs_1s, tot_1s = err_mod.query_benchmark_errors(
            con, [("src_a", "unique_id", "cluster")], threshold_w=0.0, cfg={"sources": [{"name": "a"}]}
        )
        assert tot_1s == 2
        assert len(errs_1s) == 2

        assert err_mod.query_benchmark_errors(
            con, [("src_a", "unique_id", "cluster")], threshold_w=0.0, cfg={"sources": [{"name": "a"}, {"name": "b"}]}
        ) == ([], 0)
        assert err_mod.query_benchmark_errors(
            con, [("src_a", "unique_id", "cluster"), ("src_b", "unique_id", "cluster")], threshold_w=0.0
        ) == ([], 0)

        con.execute(
            "CREATE TABLE src_MixedCase (unique_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO src_MixedCase VALUES ('1', 'c1'), ('2', 'c2'), ('3', 'c3'), ('4', 'c3'); "
            "CREATE TABLE sp_mix (source_dataset_l VARCHAR, source_dataset_r VARCHAR, unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO sp_mix VALUES ('', '', '1', '2', 5.0), ('MixedCase', 'MixedCase', '3', '4', 5.0);"
        )
        errs_mix, tot_mix = err_mod.query_benchmark_errors(
            con, [("src_MixedCase", "unique_id", "cluster")], threshold_w=0.0, scored_table="sp_mix"
        )
        assert tot_mix == 1
        assert errs_mix[0].left_id == "1"

        con.execute(
            "CREATE TABLE src_sd (unique_id VARCHAR, source_dataset VARCHAR, cluster VARCHAR); "
            "INSERT INTO src_sd VALUES ('1', 'sa', 'c1'), ('2', 'sa', 'c2'); "
            "CREATE TABLE sp_sd (source_dataset_l VARCHAR, source_dataset_r VARCHAR, unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO sp_sd VALUES ('', '', '1', '2', 5.0);"
        )
        assert (
            len(err_mod.query_benchmark_errors(con, [("src_sd", "unique_id", "cluster")], scored_table="sp_sd")[0]) == 1
        )
        con.execute("INSERT INTO src_sd VALUES ('3', 'sb', 'c3')")
        assert err_mod.query_benchmark_errors(con, [("src_sd", "unique_id", "cluster")], scored_table="sp_sd") == (
            [],
            0,
        )

        con.execute(
            "CREATE TABLE sp_ab (source_dataset_l VARCHAR, source_dataset_r VARCHAR, unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO sp_ab VALUES ('a', 'b', '1', '2', 5.0);"
        )
        tbls_ab = [("src_a", "unique_id", "cluster"), ("src_b", "unique_id", "cluster")]
        assert (
            len(
                err_mod.query_benchmark_errors(
                    con, tbls_ab, scored_table="sp_ab", cfg={"sources": [{"name": "a"}, {"name": "b"}]}
                )[0]
            )
            == 1
        )
        assert err_mod.query_benchmark_errors(con, tbls_ab, scored_table="sp_ab", cfg={"sources": [{"name": "a"}]}) == (
            [],
            0,
        )
        assert err_mod.query_benchmark_errors(con, tbls_ab, scored_table="sp_ab", cfg={"other": 1}) == ([], 0)
        assert err_mod.query_benchmark_errors(
            con, tbls_ab, scored_table="sp_ab", cfg={"link_mode": "alpha", "sources": [{"name": "a"}, {"name": "b"}]}
        ) == ([], 0)
    finally:
        con.close()


def test_query_benchmark_errors_uid_resolution_and_empty_truth() -> None:
    """Kill mutants in preferred UID resolution, empty source_dataset fallback, and internal kwarg signatures."""
    import fused_engine.api.routers.dashboard_holdout_errors as err_mod

    con = duckdb.connect(":memory:")
    try:
        con.execute(
            "CREATE TABLE src_EmptyMix (unique_id VARCHAR, source_dataset VARCHAR, cluster VARCHAR); "
            "CREATE TABLE src_p1 (unique_id VARCHAR, person_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO src_p1 VALUES ('p1', 'p1', 'c1'); "
            "CREATE TABLE src_p2 (unique_id VARCHAR, person_id VARCHAR, alt_id VARCHAR, cluster VARCHAR); "
            "INSERT INTO src_p2 VALUES ('p2', 'p2', 'p2', 'c2'); "
            "CREATE TABLE sp_uid (source_dataset_l VARCHAR, source_dataset_r VARCHAR, unique_id_l VARCHAR, unique_id_r VARCHAR, person_id_l VARCHAR, person_id_r VARCHAR, alt_id_l VARCHAR, alt_id_r VARCHAR, match_weight DOUBLE); "
            "INSERT INTO sp_uid VALUES ('p1', 'p2', 'x1', 'x2', 'p1', 'p2', 'p1', 'p2', 9.0), ('p1', 'p2', 'p1', 'p2', 'z1', 'z2', 'z1', 'z2', 5.0);"
        )
        info = err_mod._truth_table_src_info(con, tbl="src_EmptyMix", u_col="unique_id", t_col="cluster")
        assert info[3] == ["emptymix"]
        assert info[4] is False

        errs_same, tot_same = err_mod.query_benchmark_errors(
            con, [("src_p1", "person_id", "cluster"), ("src_p2", "person_id", "cluster")], scored_table="sp_uid"
        )
        assert tot_same == 1
        assert errs_same[0].match_weight == pytest.approx(9.0)

        errs_diff, tot_diff = err_mod.query_benchmark_errors(
            con, [("src_p1", "person_id", "cluster"), ("src_p2", "alt_id", "cluster")], scored_table="sp_uid"
        )
        assert tot_diff == 1
        assert errs_diff[0].match_weight == pytest.approx(5.0)

        sql_built = err_mod._build_benchmark_errors_sql(
            con, tbl_list=[("src_p1", "person_id", "cluster")], scored_table="sp_uid", cfg=None
        )
        assert "FROM" in sql_built
    finally:
        con.close()


def test_collect_dashboard_errors_modes_and_cfg(t_store: ProjectStore) -> None:
    """Kill mutants in collect_dashboard_errors mode routing, cfg precedence, and kwarg boundaries."""
    import fused_engine.api.routers.dashboard_holdout_errors as err_mod

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE src_ce (unique_id VARCHAR, cluster VARCHAR, alt_cluster VARCHAR); "
        "INSERT INTO src_ce VALUES ('1', 'c1', 'a1'), ('2', 'c1', 'a2'), ('3', 'c2', 'a2'); "
        "CREATE TABLE scored_pairs (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO scored_pairs VALUES ('1', '2', 5.0), ('3', '4', -2.0);"
    )
    t_store.write_config({"truth_column": "alt_cluster"})
    ho_err = BenchmarkErrorPair(
        left_id="5",
        right_id="6",
        src_l="default",
        src_r="default",
        match_weight=-2.0,
        error_type="fn",
        ground_truth=True,
    )
    ho_ctx = HoldoutEvalContext(
        "ls_ho", "rr_ho", [-4.0, 0.0, 4.0], [], {}, rows=[("5", "6", 1.0, "default", "default")]
    )

    with t_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_ce", name="CE", kind="human"))
        s.flush()
        s.add(
            Label(
                label_set_id="ls_ce",
                uid_l="3",
                src_l="default",
                uid_r="4",
                src_r="default",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="unc",
            )
        )
        s.commit()

        assert err_mod._holdout_errors(con, t_store, None, {}, holdout_ctx=None, threshold_w=0.0) == ([], 0)
        assert err_mod.collect_dashboard_errors(con, t_store, s, None, None, 0.0, "holdout", holdout_ctx=None) == (
            [],
            0,
        )
        assert err_mod.collect_dashboard_errors(con, t_store, s, None, None, 0.0, "benchmark", None, cfg={}) == ([], 0)
        assert err_mod.collect_dashboard_errors(
            con, t_store, s, None, None, 0.0, "benchmark", None, cfg={"truth_column": "cluster"}
        ) == ([], 0)
        assert err_mod.collect_dashboard_errors(
            con, t_store, s, None, None, 0.0, "truth", None, cfg={"truth_column": "cluster"}
        ) == ([], 0)

        non_interned_tr = "".join(["train", "ing"])
        cl_errs, cl_tot = err_mod.collect_dashboard_errors(
            con, t_store, s, None, None, 0.0, non_interned_tr, ho_ctx, precomputed_ho_errors=([ho_err], 1)
        )
        assert cl_tot == 1
        assert (cl_errs[0].left_id, cl_errs[0].right_id) == ("3", "4")

        con.execute("DROP TABLE src_ce")
        all_errs, all_tot = err_mod.collect_dashboard_errors(
            con, t_store, s, None, None, 0.0, "all", ho_ctx, precomputed_ho_errors=([ho_err], 1)
        )
        assert all_tot == 1
        assert (all_errs[0].left_id, all_errs[0].right_id) == ("3", "4")


def test_collect_dashboard_errors_clerical_pool_and_version_fallback(t_store: ProjectStore) -> None:
    """Kill mutants in _query_clerical_label_errors pool and version fallback_any resolution."""
    import fused_engine.api.routers.dashboard_holdout_errors as err_mod

    con = t_store.get_duckdb_connection()
    con.execute(
        "CREATE TABLE review_pool (unique_id_l VARCHAR, unique_id_r VARCHAR, match_weight DOUBLE); "
        "INSERT INTO review_pool VALUES ('3', '4', -2.0);"
    )
    with t_store.get_sqlite_session() as s:
        s.add(LabelSet(id="ls_cp", name="CP", kind="human"))
        s.flush()
        s.add(
            Label(
                label_set_id="ls_cp",
                uid_l="3",
                src_l="default",
                uid_r="4",
                src_r="default",
                clerical_match_score=1.0,
                reviewer="u",
                queue_source="unc",
            )
        )
        s.commit()

        rp_errs, rp_tot = err_mod.collect_dashboard_errors(con, t_store, s, None, None, 0.0, "training", None)
        assert rp_tot == 1
        assert (rp_errs[0].left_id, rp_errs[0].right_id) == ("3", "4")

        con.execute("DROP TABLE review_pool")
        bhash = "c" * 16
        t_store.write_config({"active_blocking_hash": bhash})
        sc_v2 = t_store.pairs_dir / bhash / "scored" / "v2"
        sc_v2.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({"unique_id_l": ["3"], "unique_id_r": ["4"], "match_weight": [-2.0]}), sc_v2 / "s.parquet"
        )
        assert err_mod.collect_dashboard_errors(con, t_store, s, None, "v1", 0.0, "training", None) == ([], 0)

        for p_f in sc_v2.glob("*.parquet"):
            p_f.unlink()
        pool_dir = t_store.pairs_dir / bhash / "pool"
        pool_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table({"unique_id_l": ["3"], "unique_id_r": ["4"], "match_weight": [-2.0]}),
            pool_dir / "review_pool_v2.parquet",
        )
        assert err_mod.collect_dashboard_errors(con, t_store, s, None, "v1", 0.0, "training", None) == ([], 0)
