"""SQLite-style Hypothesis RuleBasedStateMachine & Fault-Injection Integration Suite."""

from __future__ import annotations

import copy
import os
import shutil
import sqlite3
import tempfile
import threading
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import portalocker
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tenacity
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule
from sqlalchemy import select, text
from sqlalchemy.exc import OperationalError as SAOperationalError

from fused_engine import ingest, profile, sqlutil
from fused_engine.cluster.incremental import match_incremental_subgraph
from fused_engine.cluster.runner import run_cluster_job
from fused_engine.jobs.context import JobCancelledException, JobContext
from fused_engine.normalize import run_normalize_job
from fused_engine.predict import run_predict_job
from fused_engine.review import sample_review_batch_cte
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.splink_layer.training import estimate_m_from_pairwise_labels
from fused_engine.storage import database as db_mod
from fused_engine.storage import store as store_mod
from fused_engine.storage.models import Label, LabelSet, Meta, ModelVersion, ReviewRound
from fused_engine.storage.store import ProjectStore, StageName
from fused_engine.training import rollback_model_version, run_retrain_round_job, run_training_job

from .conftest import default_people_comparisons, run_job_sync

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

_PEOPLE_CSV = "\n".join(
    [
        "unique_id,first_name,surname,dob,cluster",
        "1,John,Smith,1980-01-01,1",
        "2,Jon,Smith,1980-01-01,1",
        "3,John,Smith,1980-01-01,1",
        "4,Alice,Walker,1990-05-15,2",
        "5,Alice,Walker,1990-05-15,2",
        "6,Alicia,Walker,1990-05-15,2",
        "7,Robert,Jones,1975-11-20,3",
        "8,Bob,Jones,1975-11-20,3",
        "9,Emma,Taylor,1988-08-08,4",
        "10,Emma,Taylor,1988-08-08,4",
        "11,Liam,Brown,1992-03-14,5",
        "12,Liam,Brown,1992-03-14,5",
        "13,Olivia,Davis,1985-07-22,6",
        "14,Olivia,Davis,1985-07-22,6",
        "15,Noah,Wilson,1979-12-01,7",
        "16,Ava,Evans,1995-04-19,8",
        "17,Lucas,Thomas,1983-09-30,9",
        "18,Mia,Roberts,1991-06-11,10",
        "19,Ethan,Clark,1977-02-28,11",
        "20,Zoe,Hall,1998-10-05,12",
    ]
)

_DEFAULT_MAX_EXAMPLES = hyp_settings.default.max_examples if hyp_settings.default is not None else 50
_STATEFUL_EXAMPLES = max(6, min(_DEFAULT_MAX_EXAMPLES // 8, 80))


def _canon_pair(src_a: str, uid_a: str, src_b: str, uid_b: str) -> tuple[str, str, str, str]:
    if src_a < src_b or (src_a == src_b and uid_a <= uid_b):
        return src_a, uid_a, src_b, uid_b
    return src_b, uid_b, src_a, uid_a


def _dsu_partition(nodes: set[str], edges: set[tuple[str, str]]) -> set[frozenset[str]]:
    parent = {n: n for n in nodes}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        if u in parent and v in parent:
            parent[_find(u)] = _find(v)

    groups: dict[str, set[str]] = defaultdict(set)
    for n in parent:
        groups[_find(n)].add(n)
    return {frozenset(members) for members in groups.values()}


def _assert_closed_cleanly(store: ProjectStore) -> None:
    assert store._holds_lock is False
    assert store._duckdb_con is None
    assert store._sqlite_engine is None
    assert store.lock_path.resolve() not in store_mod._PROCESS_LOCKS
    if store.lock_path.exists():
        probe_lock = portalocker.Lock(
            str(store.lock_path.resolve()), mode="a+", flags=portalocker.LOCK_EX | portalocker.LOCK_NB
        )
        probe_lock.acquire(timeout=0, fail_when_locked=True)
        probe_lock.release()


def _assert_no_temp_parquet_or_duckdb_leaks(proj_dir: Path) -> None:
    assert list(proj_dir.rglob("*.duckdb")) == []
    assert list(proj_dir.rglob("*.duckdb.wal")) == []
    for sub in ("sources", "cache", "pairs", "models"):
        folder = proj_dir / sub
        if folder.is_dir():
            leaked = [
                p for p in folder.rglob("*") if ".tmp_" in p.name or p.name.endswith((".tmp.parquet", ".part.parquet"))
            ]
            assert leaked == []


def _extract_linker_m_vector(linker: Any) -> list[float]:
    settings_dict = cast("dict[str, Any]", cast("Any", linker._settings_obj).as_dict())
    return [
        float(lvl["m_probability"])
        for comp in settings_dict["comparisons"]
        for lvl in comp["comparison_levels"]
        if not lvl.get("is_null_level")
    ]


def _verify_positive_only_m_filter(
    store: ProjectStore, model_ver: str, labels: dict[tuple[str, str, str, str, str], float | None]
) -> None:
    pos_rows = [
        (ul, ur) for (_ls, _sl, ul, _sr, ur), sc in labels.items() if sc == 1.0 and ul.isdigit() and ur.isdigit()
    ]
    if not pos_rows:
        return
    with store.get_sqlite_session() as sess:
        mv = sess.get(ModelVersion, model_ver)
        assert mv is not None
        clean_settings = {k: v for k, v in mv.settings_json.items() if not str(k).startswith("__fuse_")}
    con = store.get_duckdb_cursor()
    try:
        tbl_map = sqlutil.resolve_input_tables(con, store.read_config())
        pos_pa = pa.table(
            {
                "unique_id_l": [int(u1) for u1, _ in pos_rows],
                "unique_id_r": [int(u2) for _, u2 in pos_rows],
                "source_dataset_l": ["people" for _ in pos_rows],
                "source_dataset_r": ["people" for _ in pos_rows],
                "clerical_match_score": [1.0 for _ in pos_rows],
            }
        )
        mix_pa = pa.table(
            {
                "unique_id_l": [*(int(u1) for u1, _ in pos_rows), 1, 4],
                "unique_id_r": [*(int(u2) for _, u2 in pos_rows), 15, 16],
                "source_dataset_l": ["people" for _ in range(len(pos_rows) + 2)],
                "source_dataset_r": ["people" for _ in range(len(pos_rows) + 2)],
                "clerical_match_score": [*(1.0 for _ in pos_rows), 0.0, 0.0],
            }
        )
        con.register("_sm_pos", pos_pa)
        con.register("_sm_mix", mix_pa)
        lnk_a = create_splink_linker(con, tbl_map, clean_settings, store.temp_dir / "sm_m_a", validate_settings=False)
        lnk_b = create_splink_linker(con, tbl_map, clean_settings, store.temp_dir / "sm_m_b", validate_settings=False)
        lnk_a = estimate_m_from_pairwise_labels(lnk_a, "_sm_pos")
        lnk_b = estimate_m_from_pairwise_labels(lnk_b, "_sm_mix")
        assert _extract_linker_m_vector(lnk_a) == pytest.approx(_extract_linker_m_vector(lnk_b), abs=1e-12)
    finally:
        for rel in ("_sm_pos", "_sm_mix"):
            sqlutil.drop_rel(con, rel)
        con.close()


@dataclass
class _BackupSnapshot:
    expected_labels: dict[tuple[str, str, str, str, str], float | None]
    model_versions: list[str]
    active_model_ver: str | None
    label_set_id: str | None
    round_ids: list[str]


@hyp_settings(max_examples=_STATEFUL_EXAMPLES, stateful_step_count=12, deadline=None)
class ProjectStoreStateMachine(RuleBasedStateMachine):
    """Stateful machine exercising randomized FUSE ProjectStore lifecycle, crash recovery, and DSU invariants."""

    def __init__(self) -> None:
        super().__init__()
        self._tmp = tempfile.TemporaryDirectory(prefix="fuse_sm_")
        self.proj_dir = Path(self._tmp.name) / "sm_project"
        self.csv_path = Path(self._tmp.name) / "people.csv"
        self.csv_path.write_text(_PEOPLE_CSV + "\n", encoding="utf-8")
        self.store = ProjectStore.open_project(self.proj_dir, project_name="StatefulTest")

        self.ingested = False
        self.profiled = False
        self.normalized = False
        self.macro_gen = 0
        self.step_seq = 0

        self.ingested_uids: set[str] = set()
        self.model_versions: list[str] = []
        self.active_model_ver: str | None = None
        self.clustered_edges: dict[str, set[tuple[str, str]]] = {}
        self.clustered_thresholds: dict[str, float] = {}
        self.clustered_uids: dict[str, set[str]] = {}

        self.label_set_id: str | None = None
        self.round_ids: list[str] = []
        self.label_ts_offset = 0
        self.expected_labels: dict[tuple[str, str, str, str, str], float | None] = {}
        self.backup_snapshot: _BackupSnapshot | None = None

    def _next_job_id(self, prefix: str) -> str:
        self.step_seq += 1
        return f"{prefix}_{self.step_seq}"

    def _capture_backup_snapshot(self) -> _BackupSnapshot:
        return _BackupSnapshot(
            expected_labels=copy.deepcopy(self.expected_labels),
            model_versions=list(self.model_versions),
            active_model_ver=self.active_model_ver,
            label_set_id=self.label_set_id,
            round_ids=list(self.round_ids),
        )

    def _read_scored_edges(self, model_ver: str, threshold: float) -> set[tuple[str, str]]:
        con = self.store.get_duckdb_connection()
        scored_view = f"scored_{model_ver}"
        rows = con.execute(
            f"SELECT CAST(unique_id_l AS VARCHAR), CAST(unique_id_r AS VARCHAR) FROM {sqlutil.escape_identifier(scored_view)} WHERE match_weight >= ?",
            [threshold],
        ).fetchall()
        edges = {(min(str(u), str(v)), max(str(u), str(v))) for u, v in rows if str(u) != str(v)}
        for (_, _, ul, _, ur), sc in self.expected_labels.items():
            pair = (min(ul, ur), max(ul, ur))
            if sc == 0.0:
                edges.discard(pair)
            elif sc == 1.0 and ul != ur and ul in self.ingested_uids and ur in self.ingested_uids:
                edges.add(pair)
        return edges

    @precondition(lambda self: not self.ingested)
    @rule()
    def ingest_source(self) -> None:
        res = ingest.IngestPipeline(self.store).ingest_source("people", self.csv_path, unique_id_col="unique_id")
        assert res.row_count == 20
        cfg = {
            **self.store.read_config(),
            "link_mode": "dedupe_only",
            "sources": [
                {
                    "name": "people",
                    "file_path": str(res.parquet_path),
                    "unique_id_col": "unique_id",
                    "truth_col": "cluster",
                }
            ],
            "blocking": ["l.surname = r.surname", "l.dob = r.dob"],
            "comparisons": default_people_comparisons(),
        }
        self.store.write_config(cfg)
        init_stages: tuple[StageName, ...] = ("ingest", "blocking", "comparisons")
        for st_name in init_stages:
            self.store.mark_stage_done(st_name)
        self.ingested = True
        self.ingested_uids = {str(i) for i in range(1, 21)}

    @precondition(lambda self: self.ingested)
    @rule()
    def run_profile(self) -> None:
        job = run_job_sync(
            self.store, "profile", {"source_name": "people"}, profile.run_profile_job, job_id=self._next_job_id("prof")
        )
        assert job is not None
        assert (self.store.cache_dir / "profile_people.parquet").is_file()
        cached = profile.get_profile_cache(self.store.get_duckdb_connection(), "people")
        assert cached is not None
        assert len(cached.columns) >= 4
        self.profiled = True

    @precondition(lambda self: self.ingested)
    @rule(use_collapse=st.booleans())
    def add_or_edit_normalization_macro(self, use_collapse: bool) -> None:
        prior_stages = self.store.get_stage_state()
        done_downstream = [
            s for s in ("blocking", "comparisons", "training", "export") if prior_stages[s]["status"] == "done"
        ]

        self.macro_gen += 1
        steps = [
            {"type": "trim", "params": {}},
            {"type": "collapse_spaces" if use_collapse else "lowercase", "params": {}},
        ]
        macro = {
            "id": "m_fn_norm",
            "name": f"norm_fn_{self.macro_gen}",
            "input_column": "first_name",
            "output_column": "first_name_norm",
            "steps": steps,
        }
        cfg = {**self.store.read_config(), "macros": [macro]}
        self.store.write_config(cfg)
        updated_stages = self.store.invalidate_downstream_stages("normalize", reason="Macro chain edited")
        for st_name in done_downstream:
            assert updated_stages[st_name]["status"] == "stale"
            assert updated_stages[st_name]["stale_reason"] == "Macro chain edited"
            assert str(updated_stages[st_name]["stale_since"]).endswith("Z")

        run_job_sync(
            self.store, "normalize", {"source_name": "people"}, run_normalize_job, job_id=self._next_job_id("norm")
        )
        assert (self.store.cache_dir / "norm_people.parquet").is_file()
        ready_stages: tuple[StageName, ...] = ("normalize", "blocking", "comparisons")
        for st_name in ready_stages:
            self.store.mark_stage_done(st_name)
        self.normalized = True

    @precondition(lambda self: self.ingested)
    @rule(seed=st.sampled_from([42, 77]))
    def run_fast_em_training(self, seed: int) -> None:
        run_job_sync(
            self.store,
            "train_em",
            {"kind": "em", "max_pairs": 500, "seed": seed, "training_rule": "l.surname = r.surname"},
            run_training_job,
            job_id=self._next_job_id("em"),
        )
        mv = self.store.get_active_or_latest_model()
        assert mv is not None
        if mv.version not in self.model_versions:
            self.model_versions.append(mv.version)
        self.active_model_ver = mv.version

    @precondition(lambda self: self.active_model_ver is not None)
    @rule(threshold=st.sampled_from([-1.0, 0.0, 1.5]))
    def run_skinny_predict_and_cluster(self, threshold: float) -> None:
        assert self.active_model_ver is not None
        ver = self.active_model_ver
        run_job_sync(
            self.store,
            "score_full",
            {"mode": "full", "model_version": ver, "num_chunks": 2, "score_floor": -6.0},
            run_predict_job,
            job_id=self._next_job_id("pred"),
        )
        run_job_sync(
            self.store,
            "score_pool",
            {"mode": "pool", "model_version": ver, "pool_size": 40},
            run_predict_job,
            job_id=self._next_job_id("pool"),
        )
        run_job_sync(
            self.store,
            "cluster",
            {"model_version": ver, "threshold_match_weight": threshold},
            run_cluster_job,
            job_id=self._next_job_id("clust"),
        )

        scored_pqs = sorted(self.store.pairs_dir.glob(f"*/scored/{ver}/*.parquet"))
        assert scored_pqs
        schema_cols = set(pq.read_schema(scored_pqs[0]).names)
        assert "first_name_l" not in schema_cols
        assert "bf_first_name" not in schema_cols

        self.clustered_thresholds[ver] = threshold
        self.clustered_edges[ver] = self._read_scored_edges(ver, threshold)
        self.clustered_uids[ver] = set(self.ingested_uids)

    @precondition(lambda self: self.active_model_ver is not None and self.active_model_ver in self.clustered_edges)
    @rule()
    def create_review_round(self) -> None:
        assert self.active_model_ver is not None
        con = self.store.get_duckdb_connection()
        pool_files = sorted(self.store.pairs_dir.glob("*/pool/*.parquet"))
        scored_src: Any = pool_files if pool_files else f"scored_{self.active_model_ver}"
        batch = sample_review_batch_cte(
            con, scored_src, batch_size=4, threshold_weight=0.0, seed=42 + len(self.round_ids)
        )
        pair_ids = [f"{r['unique_id']}:{r['best_candidate_id']}" for r in batch] or ["1:2", "4:5"]
        round_id = str(uuid.uuid4())
        with self.store.uow() as sess:
            if self.label_set_id is None:
                self.label_set_id = str(uuid.uuid4())
                sess.add(LabelSet(id=self.label_set_id, name="Human Active", kind="human"))
                sess.flush()
            sess.add(
                ReviewRound(
                    id=round_id,
                    label_set_id=self.label_set_id,
                    model_in_version=self.active_model_ver,
                    record_ids_json=pair_ids,
                )
            )
        self.round_ids.append(round_id)

    @precondition(lambda self: self.ingested and self.active_model_ver is not None)
    @rule(
        pair=st.sampled_from([("1", "2"), ("4", "5"), ("7", "8"), ("9", "10"), ("1", "15"), ("4", "16")]),
        flip_order=st.booleans(),
        score=st.sampled_from([1.0, 0.0, None]),
    )
    def submit_human_label(self, pair: tuple[str, str], flip_order: bool, score: float | None) -> None:
        uid_l, uid_r = (pair[1], pair[0]) if flip_order else pair
        self.label_ts_offset += 1
        created = datetime(2026, 6, 1, tzinfo=UTC) + timedelta(seconds=self.label_ts_offset)
        with self.store.uow() as sess:
            if self.label_set_id is None:
                self.label_set_id = str(uuid.uuid4())
                sess.add(LabelSet(id=self.label_set_id, name="Human Active", kind="human"))
                sess.flush()
            round_id = self.round_ids[-1] if self.round_ids else None
            sess.add(
                Label(
                    id=str(uuid.uuid4()),
                    label_set_id=self.label_set_id,
                    uid_l=uid_l,
                    src_l="people",
                    uid_r=uid_r,
                    src_r="people",
                    clerical_match_score=score,
                    reviewer="analyst",
                    model_version=self.active_model_ver,
                    queue_source="active_learning",
                    round_id=round_id,
                    created_at=created,
                )
            )
        assert self.label_set_id is not None
        cs_l, cu_l, cs_r, cu_r = _canon_pair("people", uid_l, "people", uid_r)
        self.expected_labels[(self.label_set_id, cs_l, cu_l, cs_r, cu_r)] = score

    @precondition(lambda self: self.label_set_id is not None and any(sc == 1.0 for sc in self.expected_labels.values()))
    @rule()
    def retrain_and_vacuum_backup(self) -> None:
        assert self.label_set_id is not None
        round_id = self.round_ids[-1] if self.round_ids else None
        params: dict[str, Any] = {"kind": "retrain_round", "label_set_id": self.label_set_id, "seed": 42}
        if round_id is not None:
            params["round_id"] = round_id
        run_job_sync(
            self.store, "train_retrain_round", params, run_retrain_round_job, job_id=self._next_job_id("retrain")
        )
        assert self.store.sqlite_backup_path.is_file()
        if round_id is not None:
            with self.store.get_sqlite_session() as sess:
                rr = sess.get(ReviewRound, round_id)
                assert rr is not None
                assert rr.model_out_version is not None
                cand_mv = sess.get(ModelVersion, rr.model_out_version)
                assert cand_mv is not None
                assert cand_mv.kind == "labels"
                assert cand_mv.applied is False
                rollback_model_version(sess, self.store, target_version=rr.model_out_version)
            self.store.backup_sqlite()
        mv = self.store.get_active_or_latest_model()
        assert mv is not None
        assert mv.kind == "labels"
        assert mv.applied is True
        if mv.version not in self.model_versions:
            self.model_versions.append(mv.version)
        self.active_model_ver = mv.version
        _verify_positive_only_m_filter(self.store, mv.version, self.expected_labels)
        self.backup_snapshot = self._capture_backup_snapshot()

    @precondition(lambda self: self.ingested)
    @rule()
    def cancel_mid_job_and_reopen_hydrate(self) -> None:
        cancel_ev = threading.Event()
        cancel_ev.set()
        ctx = JobContext(
            job_id=self._next_job_id("cancel"),
            kind="train_em",
            params={"kind": "em", "training_rule": "l.surname = r.surname"},
            store=self.store,
            cancel_flag=cancel_ev,
        )
        with pytest.raises(JobCancelledException, match="cancelled"):
            run_training_job(ctx)
        _assert_no_temp_parquet_or_duckdb_leaks(self.proj_dir)

        self.store.close()
        _assert_closed_cleanly(self.store)
        self.store = ProjectStore.open_project(self.proj_dir, hydrate=True)
        con = self.store.get_duckdb_connection()
        views = {str(r[0]) for r in con.execute("SELECT view_name FROM duckdb_views() WHERE NOT internal").fetchall()}
        assert "src_people" in views
        if self.normalized:
            assert "norm_people" in views
        if self.active_model_ver and self.active_model_ver in self.clustered_edges:
            assert "clusters" in views
            assert f"clusters_{self.active_model_ver}" in views

    @precondition(lambda self: self.backup_snapshot is not None and self.store.sqlite_backup_path.is_file())
    @rule()
    def corrupt_primary_sqlite_and_recover_from_bak(self) -> None:
        assert self.backup_snapshot is not None
        snap = self.backup_snapshot
        self.store.close()
        _assert_closed_cleanly(self.store)

        self.store.sqlite_path.write_bytes(b"CORRUPT_SQLITE_PRIMARY_HEADER_BYTES!" * 64)
        for suffix in ("-wal", "-shm"):
            (self.proj_dir / f"project.sqlite{suffix}").unlink(missing_ok=True)

        bad_con = sqlite3.connect(self.store.sqlite_path)
        try:
            with pytest.raises(sqlite3.DatabaseError):
                bad_con.execute("SELECT * FROM meta").fetchall()
        finally:
            bad_con.close()

        tmp_restore = self.proj_dir / "project.sqlite.restore_tmp"
        shutil.copy2(self.store.sqlite_backup_path, tmp_restore)
        sqlutil.replace_atomic(tmp_restore, self.store.sqlite_path)
        self.store.yaml_path.unlink(missing_ok=True)

        self.store = ProjectStore.open_project(self.proj_dir, hydrate=True)
        self.expected_labels = copy.deepcopy(snap.expected_labels)
        self.model_versions = list(snap.model_versions)
        self.active_model_ver = snap.active_model_ver
        self.label_set_id = snap.label_set_id
        self.round_ids = list(snap.round_ids)

    @precondition(lambda self: len(self.model_versions) >= 2)
    @rule()
    def rollback_model(self) -> None:
        candidates = [v for v in self.model_versions if v != self.active_model_ver]
        assert candidates
        target_ver = candidates[0]
        with self.store.get_sqlite_session() as sess:
            rolled = rollback_model_version(sess, self.store, target_version=target_ver)
            assert rolled.version == target_ver
        self.active_model_ver = target_ver

    @precondition(lambda self: self.active_model_ver is not None and self.active_model_ver in self.clustered_edges)
    @rule()
    def incremental_match_touched_subgraph(self) -> None:
        assert self.active_model_ver is not None
        ver = self.active_model_ver
        con = self.store.get_duckdb_connection()
        threshold = self.clustered_thresholds[ver]
        before_map = dict(
            con.execute("SELECT CAST(unique_id AS VARCHAR), CAST(cluster_id AS VARCHAR) FROM clusters").fetchall()
        )
        target_uid = "1"
        target_cluster = before_map[target_uid]
        untouched_uids = {u for u, cid in before_map.items() if cid != target_cluster}

        self.step_seq += 1
        uid_join = f"inc_j_{self.step_seq}"
        uid_solo = f"inc_s_{self.step_seq}"
        deltas = [
            {
                "unique_id": uid_join,
                "first_name": "John",
                "surname": "Smith",
                "dob": "1980-01-01",
                "candidate_links": [{"target_uid": target_uid, "match_weight": threshold + 5.0}],
            },
            {
                "unique_id": uid_solo,
                "first_name": "Zelda",
                "surname": "Unmatched",
                "dob": "2001-01-01",
                "candidate_links": [{"target_uid": target_uid, "match_weight": threshold - 5.0}],
            },
        ]
        res = match_incremental_subgraph(
            con=con,
            store=self.store,
            new_records=deltas,
            clusters_table=f"clusters_{ver}",
            threshold_weight=threshold,
            model_version=ver,
            persist=True,
        )
        by_uid = {a["unique_id"]: a for a in res["assigned"]}
        assert by_uid[uid_join]["status"] == "joined"
        assert by_uid[uid_solo]["status"] == "singleton"

        after_map = dict(
            con.execute("SELECT CAST(unique_id AS VARCHAR), CAST(cluster_id AS VARCHAR) FROM clusters").fetchall()
        )
        for u in untouched_uids:
            assert after_map[u] == before_map[u]

        self.clustered_uids[ver].update((uid_join, uid_solo))
        self.clustered_edges[ver].add((uid_join, target_uid))

    @invariant()
    def inv_a_sqlite_integrity_check_ok(self) -> None:
        with self.store.get_sqlite_engine().connect() as conn:
            assert conn.exec_driver_sql("PRAGMA integrity_check;").scalar() == "ok"
            assert conn.exec_driver_sql("PRAGMA foreign_key_check;").fetchall() == []
        if self.store.sqlite_backup_path.is_file():
            bak_con = sqlite3.connect(self.store.sqlite_backup_path)
            try:
                assert bak_con.execute("PRAGMA integrity_check;").fetchone() == ("ok",)
            finally:
                bak_con.close()

    @invariant()
    def inv_b_yaml_matches_sqlite_state(self) -> None:
        assert not self.store.yaml_path.exists()
        read_cfg = self.store.read_config()
        with self.store.get_sqlite_session() as sess:
            meta = sess.get(Meta, 1)
            assert meta is not None
            assert read_cfg == meta.draft_config_json
            applied_mvs = list(sess.scalars(select(ModelVersion).where(ModelVersion.applied.is_(True))).all())
            if self.active_model_ver is not None:
                assert len(applied_mvs) == 1
                assert applied_mvs[0].version == self.active_model_ver
                assert read_cfg.get("active_model_version") == self.active_model_ver

    @invariant()
    def inv_c_labels_current_canonical_and_positive_filter(self) -> None:
        with self.store.get_sqlite_session() as sess:
            rows = (
                sess.execute(
                    text(
                        "SELECT label_set_id, unique_id_l, source_dataset_l, unique_id_r, source_dataset_r, uid_l, src_l, uid_r, src_r, clerical_match_score FROM labels_current"
                    )
                )
                .mappings()
                .all()
            )
            actual: dict[tuple[str, str, str, str, str], float | None] = {}
            for r in rows:
                ul, sl, ur, sr = (
                    str(r["unique_id_l"]),
                    str(r["source_dataset_l"]),
                    str(r["unique_id_r"]),
                    str(r["source_dataset_r"]),
                )
                assert (ul, sl, ur, sr) == (str(r["uid_l"]), str(r["src_l"]), str(r["uid_r"]), str(r["src_r"]))
                assert sl < sr or (sl == sr and ul <= ur)
                sc = None if r["clerical_match_score"] is None else float(r["clerical_match_score"])
                actual[(str(r["label_set_id"]), sl, ul, sr, ur)] = sc
            assert actual == self.expected_labels

            pos_sql_cnt = sess.execute(
                text("SELECT COUNT(*) FROM labels_current WHERE clerical_match_score = 1.0")
            ).scalar()
            expected_pos_cnt = sum(1 for v in self.expected_labels.values() if v == 1.0)
            assert int(pos_sql_cnt or 0) == expected_pos_cnt

    @invariant()
    def inv_d_clusters_match_dsu_oracle_zero_duplicate_singletons(self) -> None:
        ver = self.active_model_ver
        if ver is None or ver not in self.clustered_edges:
            return
        con = self.store.get_duckdb_connection()
        if not sqlutil.table_exists(con, "clusters"):
            return
        rows = con.execute("SELECT CAST(cluster_id AS VARCHAR), CAST(unique_id AS VARCHAR) FROM clusters").fetchall()
        expected_uids = self.clustered_uids[ver]
        seen_uids = [str(u) for _, u in rows]
        assert len(seen_uids) == len(expected_uids)
        assert set(seen_uids) == expected_uids

        actual_groups: dict[str, set[str]] = defaultdict(set)
        for cid, uid in rows:
            actual_groups[str(cid)].add(str(uid))
        actual_partition = {frozenset(m) for m in actual_groups.values()}
        oracle_partition = _dsu_partition(expected_uids, self.clustered_edges[ver])
        assert actual_partition == oracle_partition

    @invariant()
    def inv_e_zero_leaked_temp_or_lock_handles(self) -> None:
        assert self.store._holds_lock is True
        _assert_no_temp_parquet_or_duckdb_leaks(self.proj_dir)

    def teardown(self) -> None:
        self.store.close()
        _assert_closed_cleanly(self.store)
        _assert_no_temp_parquet_or_duckdb_leaks(self.proj_dir)
        self._tmp.cleanup()


TestProjectStoreStateMachine = ProjectStoreStateMachine.TestCase


def _assert_all_machine_invariants(sm: ProjectStoreStateMachine) -> None:
    sm.inv_a_sqlite_integrity_check_ok()
    sm.inv_b_yaml_matches_sqlite_state()
    sm.inv_c_labels_current_canonical_and_positive_filter()
    sm.inv_d_clusters_match_dsu_oracle_zero_duplicate_singletons()
    sm.inv_e_zero_leaked_temp_or_lock_handles()


def test_state_machine_full_12_transition_deterministic_walk() -> None:
    """Deterministic end-to-end walk exercising every single state-machine rule and invariant."""
    sm = ProjectStoreStateMachine()
    try:
        _assert_all_machine_invariants(sm)
        sm.ingest_source()
        _assert_all_machine_invariants(sm)
        sm.run_profile()
        _assert_all_machine_invariants(sm)
        sm.add_or_edit_normalization_macro(use_collapse=False)
        _assert_all_machine_invariants(sm)
        sm.run_fast_em_training(seed=42)
        _assert_all_machine_invariants(sm)
        sm.run_skinny_predict_and_cluster(threshold=0.0)
        _assert_all_machine_invariants(sm)
        sm.create_review_round()
        _assert_all_machine_invariants(sm)
        sm.submit_human_label(pair=("1", "2"), flip_order=True, score=1.0)
        _assert_all_machine_invariants(sm)
        sm.submit_human_label(pair=("4", "5"), flip_order=False, score=1.0)
        _assert_all_machine_invariants(sm)
        sm.submit_human_label(pair=("1", "15"), flip_order=True, score=0.0)
        _assert_all_machine_invariants(sm)
        sm.retrain_and_vacuum_backup()
        _assert_all_machine_invariants(sm)
        sm.run_skinny_predict_and_cluster(threshold=0.0)
        _assert_all_machine_invariants(sm)
        sm.incremental_match_touched_subgraph()
        _assert_all_machine_invariants(sm)
        sm.run_skinny_predict_and_cluster(threshold=0.0)
        _assert_all_machine_invariants(sm)
        sm.incremental_match_touched_subgraph()
        _assert_all_machine_invariants(sm)
        sm.cancel_mid_job_and_reopen_hydrate()
        _assert_all_machine_invariants(sm)
        sm.corrupt_primary_sqlite_and_recover_from_bak()
        _assert_all_machine_invariants(sm)
        sm.rollback_model()
        _assert_all_machine_invariants(sm)
    finally:
        sm.teardown()


def test_fault_injection_sqlite_operational_error_retriable_uow(tmp_path: Path) -> None:
    """Deterministic fault injection for sqlite3.OperationalError('database is locked') on @retriable_uow and ProjectStore.uow()."""
    with ProjectStore.open_project(tmp_path / "uow_fault_proj") as store:
        orig_factory = store._session_factory
        assert orig_factory is not None
        commit_attempts = 0

        def _flaky_session_factory() -> Session:
            sess = orig_factory()
            orig_commit = sess.commit

            def _injected_commit() -> None:
                nonlocal commit_attempts
                commit_attempts += 1
                if commit_attempts <= 2:
                    raise sqlite3.OperationalError("database is locked")
                orig_commit()

            sess.commit = _injected_commit  # type: ignore[method-assign]
            return sess

        store._session_factory = _flaky_session_factory  # type: ignore[assignment]
        try:
            with store.uow() as sess:
                sess.add(LabelSet(id="ls_uow_ok", name="Recovered UoW", kind="human"))
        finally:
            store._session_factory = orig_factory
        assert commit_attempts == 3

        calls = 0

        @db_mod.retriable_uow(max_retries=2, base_delay=0.001, max_delay=0.005, jitter=False)
        def _exhausted_uow(s: Session) -> None:
            nonlocal calls
            calls += 1
            s.add(LabelSet(id="ls_never_persisted", name="Exhausted", kind="human"))
            raise SAOperationalError("INSERT INTO label_sets", {}, sqlite3.OperationalError("database is locked"))

        with store.get_sqlite_session() as check_sess:
            with pytest.raises(SAOperationalError, match="database is locked"):
                _exhausted_uow(check_sess)
            assert calls == 2
            assert check_sess.get(LabelSet, "ls_uow_ok") is not None
            assert check_sess.get(LabelSet, "ls_never_persisted") is None
        with store.get_sqlite_engine().connect() as conn:
            assert conn.exec_driver_sql("PRAGMA integrity_check;").scalar() == "ok"


def test_fault_injection_winerror5_permission_retry_atomic_parquet_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deterministic fault injection for PermissionError (WinError 5) retry and exhaustion on atomic Parquet replace."""
    monkeypatch.setattr(sqlutil.replace_atomic.retry, "wait", tenacity.wait_none())

    with ProjectStore.open_project(tmp_path / "pq_fault_proj") as store:
        target_pq = store.cache_dir / "norm_people.parquet"
        orig_replace = Path.replace
        transient_calls = 0

        def _transient_winerror5(self_path: Path, dst: Path) -> Path:
            nonlocal transient_calls
            if dst.resolve() == target_pq.resolve():
                transient_calls += 1
                if transient_calls <= 2:
                    raise PermissionError(13, "Access is denied", str(self_path), 5, str(dst))
            return orig_replace(self_path, dst)

        with monkeypatch.context() as mp:
            mp.setattr(Path, "replace", _transient_winerror5)
            rows = store.write_parquet_atomic(
                "SELECT 1 AS unique_id, 'alice' AS first_name UNION ALL SELECT 2, 'bob'",
                target_pq,
                mount_view_as="norm_people",
            )

        assert transient_calls == 3
        assert rows == 2
        assert pq.read_metadata(target_pq).row_group(0).column(0).compression == "ZSTD"
        assert store.get_duckdb_connection().execute("SELECT COUNT(*) FROM norm_people").fetchone() == (2,)
        assert list(store.cache_dir.glob("*.tmp*")) == []

        persistent_calls = 0

        def _persistent_winerror5(self_path: Path, dst: Path) -> Path:
            nonlocal persistent_calls
            if dst.resolve() == target_pq.resolve():
                persistent_calls += 1
                raise PermissionError(13, "Access is denied", str(self_path), 5, str(dst))
            return orig_replace(self_path, dst)

        with monkeypatch.context() as mp:
            mp.setattr(Path, "replace", _persistent_winerror5)
            with pytest.raises(PermissionError, match="Access is denied") as exc_info:
                store.write_parquet_atomic(
                    "SELECT 99 AS unique_id, 'corrupt' AS first_name", target_pq, mount_view_as="norm_people"
                )
            if os.name == "nt":
                assert getattr(exc_info.value, "winerror", None) == 5
            else:
                assert exc_info.value.errno == 13

        assert persistent_calls == 5
        assert list(store.cache_dir.glob("*.tmp*")) == []
        assert pq.read_table(target_pq).to_pydict() == {"unique_id": [1, 2], "first_name": ["alice", "bob"]}
