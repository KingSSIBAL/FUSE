"""Review router endpoints for label sets, active-learning rounds, retrain, and holdout sampling."""

from __future__ import annotations

import contextlib
import math
import re
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, cast

import pyarrow.parquet as pq
from fastapi import APIRouter, Body, Depends, HTTPException, status
from sqlalchemy import select, text

from fused_engine.api.deps import (
    find_pool_parquets,
    find_scored_parquets,
    get_current_store,
    preferred_uid_from_cfg,
    prob,
    verify_token,
)
from fused_engine.api.routers.dashboard import compute_source_row_counts
from fused_engine.api.routers.review_common import (
    candidate_uid_fragments,
    is_holdout_round,
    is_single_source_cfg,
    known_sources_from_cfg,
    load_round_candidate_pairs,
    query_matching_uids,
    review_hook,
    round_labeled_counts,
    round_to_response,
    split_anchor_source_uid,
    split_pair_id,
)
from fused_engine.cache import invalidate_cache_sync
from fused_engine.jobs.manager import job_manager
from fused_engine.predict import scored_files_cover_cutpoint
from fused_engine.review import (
    estimate_active_inference_metrics_duckdb,
    materialize_round_candidates,
    sample_review_batch_cte,
)
from fused_engine.schemas import (
    HoldoutSampleRequest,
    JobSubmitResponse,
    LabelSetCreateRequest,
    LabelSetSummary,
    ReviewCursorUpdateRequest,
    ReviewRoundCreateRequest,
)
from fused_engine.schemas.review_outputs import (
    HoldoutSampleDetailResponse,
    OasisActiveInferenceMetrics,
    ReviewRoundDetailResponse,
)
from fused_engine.sqlutil import (
    canonical_source_name,
    escape_identifier,
    is_valid_parquet,
    resolve_input_tables,
    resolve_pair_id_col,
    resolve_project_seed,
    sql_str,
    table_exists,
)
from fused_engine.storage.database import with_db_retry
from fused_engine.storage.models import (
    Label,
    LabelSet,
    ModelVersion,
    ReviewRound,
    _uuid7_str,
    resolve_model_version,
    version_variants,
)
from fused_engine.storage.store import ProjectStore
from fused_engine.training import (
    discover_holdout_pair_files,
    persist_holdout_sample_round,
    run_holdout_benchmark_job,
    run_retrain_round_job,
)

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

router = APIRouter(tags=["Review"])


@router.get("/review/label-sets", response_model=list[LabelSetSummary], dependencies=[Depends(verify_token)])
def list_label_sets(store: ProjectStore = Depends(get_current_store)) -> list[LabelSetSummary]:
    with store.get_sqlite_session() as session:
        return [
            LabelSetSummary(id=s.id, name=s.name, kind=s.kind, created_at=s.created_at.isoformat())
            for s in session.execute(select(LabelSet).order_by(LabelSet.created_at.asc())).scalars()
        ]


@router.post(
    "/review/label-sets",
    response_model=LabelSetSummary,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(verify_token)],
)
def create_label_set(req: LabelSetCreateRequest, store: ProjectStore = Depends(get_current_store)) -> LabelSetSummary:
    @with_db_retry()
    def _create() -> LabelSetSummary:
        with store.get_sqlite_session() as session:
            s = LabelSet(id=_uuid7_str(), name=req.name, kind=req.kind, created_at=datetime.now(UTC))
            session.add(s)
            session.commit()
            return LabelSetSummary(id=s.id, name=s.name, kind=s.kind, created_at=s.created_at.isoformat())

    return _create()


@router.get("/review/rounds", response_model=list[ReviewRoundDetailResponse], dependencies=[Depends(verify_token)])
def list_review_rounds(
    label_set_id: str | None = None, store: ProjectStore = Depends(get_current_store)
) -> list[ReviewRoundDetailResponse]:
    with store.get_sqlite_session() as session:
        q = select(ReviewRound).where(ReviewRound.label_set_id == label_set_id) if label_set_id else select(ReviewRound)
        rows = list(session.execute(q.order_by(ReviewRound.started_at.desc())).scalars())
        counts = round_labeled_counts(session, [r.id for r in rows], store=store)
        ls_kinds = {str(s.id): str(s.kind) for s in session.scalars(select(LabelSet))}
        return [
            round_to_response(r, labeled_count=counts.get(r.id, 0), label_set_kind=ls_kinds.get(r.label_set_id))
            for r in rows
        ]


def _add_seen_uid(
    seen: set[str], uid: str, src: str | None, eff_sources: set[str], *, single_source: bool = False
) -> None:
    s_clean = str(src).strip() if src is not None else ""
    is_default = not s_clean or s_clean.lower() == "default"
    if single_source or is_default:
        seen.update((uid, f"default:{uid}", *([f"{s_clean}:{uid}"] if s_clean and is_default else [])))
    targets = (
        [s_clean] if (s_clean and not is_default) else ([str(s).strip() for s in eff_sources] if is_default else [])
    )
    for t in targets:
        if t and t.lower() != "default":
            cs = re.sub(r"^src_", "", re.sub(r"^norm_", "", t, flags=re.IGNORECASE), flags=re.IGNORECASE)
            cs_low = cs.lower()
            seen.update(
                (
                    f"{t}:{uid}",
                    f"{t.lower()}:{uid}",
                    f"{cs}:{uid}",
                    f"{cs_low}:{uid}",
                    f"src_{cs}:{uid}",
                    f"src_{cs_low}:{uid}",
                    f"norm_{cs}:{uid}",
                    f"norm_{cs_low}:{uid}",
                )
            )


def _cached_round_pairs(
    con: Any,
    store: ProjectStore | None,
    rid: Any,
    preferred_uid: str | None,
    cache: dict[str, set[tuple[str | None, str, str | None, str]]] | None,
) -> set[tuple[str | None, str, str | None, str]]:
    if store is None or not rid:
        return set()
    s_rid = str(rid)
    if cache is not None and s_rid in cache:
        return cache[s_rid]
    res = load_round_candidate_pairs(con, store, s_rid, preferred_uid=preferred_uid)
    if cache is not None:
        cache[s_rid] = res
    return res


def _add_round_item_uids(
    seen: set[str],
    s_item: str,
    eff_sources: set[str],
    eff_uids: set[str],
    round_pairs: set[tuple[str | None, str, str | None, str]],
    *,
    single_source: bool,
) -> None:
    if s_item in eff_uids:
        _add_seen_uid(seen, s_item, None, eff_sources, single_source=single_source)
    elif pair := split_pair_id(
        s_item, known_sources=eff_sources, known_uids=eff_uids, known_pairs=round_pairs, single_source=single_source
    ):
        _add_seen_uid(seen, pair[1], pair[0], eff_sources, single_source=single_source)
        _add_seen_uid(seen, pair[3], pair[2], eff_sources, single_source=single_source)
    elif anc := split_anchor_source_uid(s_item, eff_sources):
        _add_seen_uid(seen, anc[1], anc[0], eff_sources, single_source=single_source)
    else:
        _add_seen_uid(seen, s_item, None, eff_sources, single_source=single_source)


def _collect_seen_uids(
    prior_rounds: list[Any],
    prior_labels: list[Any],
    *,
    known_sources: Iterable[str] | None = None,
    known_uids: set[str] | None = None,
    single_source: bool = False,
    store: ProjectStore | None = None,
    con: Any | None = None,
    preferred_uid: str | None = None,
    round_pairs_cache: dict[str, set[tuple[str | None, str, str | None, str]]] | None = None,
) -> set[str]:
    seen: set[str] = set()
    eff_sources = {*(str(s) for s in (known_sources or ()) if s), "default"}
    eff_uids = set(known_uids or ())
    for lbl in prior_labels:
        src_l, uid_l, src_r, uid_r = lbl if isinstance(lbl, tuple) else (lbl.src_l, lbl.uid_l, lbl.src_r, lbl.uid_r)
        for src, uid in ((src_l, uid_l), (src_r, uid_r)):
            if src:
                eff_sources.add(str(src))
            u_str = str(uid)
            eff_uids.add(u_str)
            _add_seen_uid(seen, u_str, str(src) if src else None, eff_sources, single_source=single_source)
    for pr in prior_rounds:
        round_pairs = _cached_round_pairs(con, store, getattr(pr, "id", None), preferred_uid, round_pairs_cache)
        for item in pr.record_ids_json or []:
            _add_round_item_uids(seen, str(item), eff_sources, eff_uids, round_pairs, single_source=single_source)
    return seen


def _collect_suspicious_uids(active_model: ModelVersion | None) -> list[str]:
    if not active_model or not isinstance(active_model.metrics_json, dict):
        return []
    raw_susp = active_model.metrics_json.get("suspicious_uids", [])
    uids = [str(u) for u in raw_susp] if isinstance(raw_susp, list) else []
    cm = active_model.metrics_json.get("cluster_metrics")
    for sc in cm.get("suspicious_clusters", []) if isinstance(cm, dict) else []:
        for edge in sc.get("bridge_edges", []) if isinstance(sc, dict) else []:
            if isinstance(edge, (list, tuple)) and len(edge) >= 2:
                uids.extend([str(edge[0]), str(edge[1])])
    return uids


def _discover_pair_parquets(store: ProjectStore, model_ver: str) -> tuple[list[str], list[str]]:
    if store.in_memory or not store.pairs_dir.exists():
        return [], []
    pool_paths = find_pool_parquets(store, model_ver, fallback_any=False)
    scored_paths = find_scored_parquets(store, model_ver, fallback_any=False)
    if scored_paths:
        variants = set(version_variants(model_ver))
        stems = {f"scored_{v}" for v in variants} | {v for v in variants if v and not (v.isascii() and v.isdigit())}
        bases = {p.parent for p in scored_paths} | {p.parent.parent for p in scored_paths if p.parent.name in variants}
        scored_paths = [
            *scored_paths,
            *(c for b in bases for st in stems if (c := b / f"{st}.parquet").is_file() and is_valid_parquet(c)),
        ]
    return sorted({str(p) for p in pool_paths}), sorted({str(p) for p in scored_paths})


def _format_round_pair_id(src_l: Any, uid_l: Any, src_r: Any, uid_r: Any) -> str:
    s_l, u_l = str(src_l or "default"), str(uid_l)
    s_r, u_r = str(src_r or "default"), str(uid_r)
    if s_l != "default" or s_r != "default" or ":" in u_l or ":" in u_r:
        return f"{s_l}:{u_l}:{s_r}:{u_r}"
    return f"{u_l}:{u_r}"


def _canon_batch_src(val: Any) -> str:
    s = re.sub(r"^(?:norm_|src_|input_)+", "", str(val or "default").strip(), flags=re.IGNORECASE).lower()
    return s or "default"


def dedup_and_format_batch(batch: list[dict[str, Any]], sample_size: int) -> tuple[list[dict[str, Any]], list[str]]:
    dedup: list[dict[str, Any]] = []
    seen_canon: set[tuple[tuple[str, str], tuple[str, str]]] = set()
    for r in batch:
        u_a = str(r["unique_id"])
        b_id = r.get("best_candidate_id")
        if b_id is not None:
            k_a = (_canon_batch_src(r.get("source_dataset")), u_a)
            k_b = (_canon_batch_src(r.get("best_candidate_src")), str(b_id))
            canon = (k_a, k_b) if k_a <= k_b else (k_b, k_a)
            if canon in seen_canon:
                continue
            seen_canon.add(canon)
        dedup.append(r)
        if len(dedup) >= sample_size:
            break
    ids = [
        _format_round_pair_id(
            r.get("source_dataset"), r["unique_id"], r.get("best_candidate_src"), r["best_candidate_id"]
        )
        if r.get("best_candidate_id") is not None
        else str(r["unique_id"])
        for r in dedup
    ]
    return dedup, ids


def _nonempty_table(con: Any, name: str) -> bool:
    return (
        table_exists(con, name)
        and con.execute(f"SELECT 1 FROM {escape_identifier(name)} LIMIT 1").fetchone() is not None  # noqa: S608
    )


def _collect_seen_pairs(
    prior_rounds: list[Any],
    prior_labels: list[Any],
    *,
    known_sources: Iterable[str] | None = None,
    known_uids: set[str] | None = None,
    single_source: bool = False,
    store: ProjectStore | None = None,
    con: Any | None = None,
    preferred_uid: str | None = None,
    round_pairs_cache: dict[str, set[tuple[str | None, str, str | None, str]]] | None = None,
) -> list[tuple[str, str, str, str]]:
    pairs: set[tuple[str, str, str, str]] = set()
    eff_sources = {*(str(s) for s in (known_sources or ()) if s), "default"}
    eff_uids = set(known_uids or ())
    for lbl in prior_labels:
        sl, ul, sr, ur = lbl if isinstance(lbl, tuple) else (lbl.src_l, lbl.uid_l, lbl.src_r, lbl.uid_r)
        s_a, u_a, s_b, u_b = str(sl or "default"), str(ul), str(sr or "default"), str(ur)
        pairs.add((s_a, u_a, s_b, u_b) if (s_a, u_a) <= (s_b, u_b) else (s_b, u_b, s_a, u_a))
    for pr in prior_rounds:
        round_pairs = _cached_round_pairs(con, store, getattr(pr, "id", None), preferred_uid, round_pairs_cache)
        for item in pr.record_ids_json or []:
            s_item = str(item)
            if s_item not in eff_uids and (
                pair := split_pair_id(
                    s_item,
                    known_sources=eff_sources,
                    known_uids=eff_uids,
                    known_pairs=round_pairs,
                    single_source=single_source,
                )
            ):
                s_a, u_a, s_b, u_b = str(pair[0] or "default"), str(pair[1]), str(pair[2] or "default"), str(pair[3])
                pairs.add((s_a, u_a, s_b, u_b) if (s_a, u_a) <= (s_b, u_b) else (s_b, u_b, s_a, u_a))
    return sorted(pairs)


def _prune_completed_round_candidates(store: ProjectStore, prior_rounds: list[Any]) -> None:
    if store.in_memory:
        return
    rdir = store.project_dir / "review"
    for pr in prior_rounds:
        if getattr(pr, "status", None) in ("completed", "aborted") and (rid := getattr(pr, "id", None)):
            with contextlib.suppress(OSError):
                (rdir / f"round_{rid}_candidates.parquet").unlink(missing_ok=True)


def _nonempty_parquets(files: list[str]) -> list[str]:
    out: list[str] = []
    for f in files:
        try:
            if pq.read_metadata(f).num_rows > 0:
                out.append(f)
        except Exception:
            out.append(f)
    return out


def _find_incremental_edge_parquets(store: ProjectStore, model_ver: str, ne_scored: list[str]) -> list[str]:
    from_scored = [f for f in ne_scored if Path(f).name == "incremental_edges.parquet"]
    if from_scored or store.in_memory or not store.pairs_dir.is_dir():
        return from_scored
    variants = set(version_variants(model_ver))
    extra = [
        str(p)
        for p in sorted(store.pairs_dir.rglob("incremental_edges.parquet"))
        if p.is_file() and (p.parent == store.pairs_dir or p.parent.name in variants) and is_valid_parquet(p)
    ]
    return _nonempty_parquets(extra)


def _resolve_active_pool_sources(con: Any, store: ProjectStore, model_ver: str) -> tuple[Any, Any]:
    pool_files, scored_files = _discover_pair_parquets(store, model_ver)
    ne_pools, ne_scored = _nonempty_parquets(pool_files), _nonempty_parquets(scored_files)
    inc_files = _find_incremental_edge_parquets(store, model_ver, ne_scored)
    merged_pools = list(dict.fromkeys([*ne_pools, *inc_files]))
    has_full_scored = any(Path(f).name != "incremental_edges.parquet" for f in ne_scored)
    pool_src: Any = merged_pools or ne_scored
    cand_src: Any = ne_scored if has_full_scored else (list(dict.fromkeys([*ne_scored, *ne_pools])) or None)
    if pool_src:
        return pool_src, cand_src
    has_pool = _nonempty_table(con, "review_pool")
    has_scored = _nonempty_table(con, "scored_pairs")
    pool_tbl = "review_pool" if has_pool else ("scored_pairs" if has_scored else None)
    cand_tbl = "scored_pairs" if has_scored else ("review_pool" if has_pool else None)
    return pool_tbl, cand_tbl


def _fallback_raw_parquet_pairs(con: Any, pool_src: list[str], pref_uid: str | None, limit_n: int) -> list[str]:
    p_cols = list(con.read_parquet(pool_src, union_by_name=True).columns)
    pmap = {c.lower(): c for c in p_cols}
    id_l = escape_identifier(
        resolve_pair_id_col(p_cols, "l", preferred_uid=pref_uid, default="unique_id_l") or "unique_id_l"
    )
    id_r = escape_identifier(
        resolve_pair_id_col(p_cols, "r", preferred_uid=pref_uid, default="unique_id_r") or "unique_id_r"
    )
    sl_sql = (
        f"COALESCE(CAST({escape_identifier(pmap['source_dataset_l'])} AS VARCHAR), 'default')"
        if "source_dataset_l" in pmap
        else "'default'"
    )
    sr_sql = (
        f"COALESCE(CAST({escape_identifier(pmap['source_dataset_r'])} AS VARCHAR), 'default')"
        if "source_dataset_r" in pmap
        else "'default'"
    )
    rows = con.execute(
        f"SELECT {sl_sql}, CAST({id_l} AS VARCHAR), {sr_sql}, CAST({id_r} AS VARCHAR) FROM read_parquet(?, union_by_name=true) LIMIT ?",  # noqa: S608
        [pool_src, limit_n],
    ).fetchall()
    return [_format_round_pair_id(r[0], r[1], r[2], r[3]) for r in rows]


def _run_active_cte_sample(
    con: Any,
    pool_src: Any,
    req: ReviewRoundCreateRequest,
    threshold_w: float,
    round_seed: int,
    seen_uids: set[str],
    seen_pairs: list[tuple[str, str, str, str]],
    susp: list[str] | None,
    pref_uid: str | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    sampler = review_hook("sample_review_batch_cte", sample_review_batch_cte)
    batch = sampler(
        con,
        pool_src,
        batch_size=req.sample_size,
        threshold_weight=threshold_w,
        seed=round_seed,
        seen_uids=sorted(seen_uids) or None,
        seen_pairs=seen_pairs or None,
        suspicious_uids=susp,
        mix_uncertain=req.mix_uncertain,
        mix_random=req.mix_random,
        mix_suspicious=req.mix_suspicious,
        preferred_uid=pref_uid,
        dedup_pairs=True,
    )
    dedup, sample_ids = dedup_and_format_batch(batch, req.sample_size)
    if not seen_uids or len(dedup) >= req.sample_size:
        return dedup, sample_ids
    extra_seen = [
        *seen_pairs,
        *(
            (
                str(r.get("source_dataset") or "default"),
                str(r["unique_id"]),
                str(r.get("best_candidate_src") or "default"),
                str(r["best_candidate_id"]),
            )
            for r in dedup
            if r.get("best_candidate_id") is not None
        ),
    ]
    extra = sampler(
        con,
        pool_src,
        batch_size=req.sample_size - len(dedup),
        threshold_weight=threshold_w,
        seed=round_seed,
        seen_uids=None,
        seen_pairs=extra_seen or None,
        suspicious_uids=susp,
        mix_uncertain=req.mix_uncertain,
        mix_random=req.mix_random,
        mix_suspicious=req.mix_suspicious,
        preferred_uid=pref_uid,
        dedup_pairs=True,
    )
    return dedup_and_format_batch([*dedup, *extra], req.sample_size) if extra else (dedup, sample_ids)


def _round_candidates_min_weight(threshold_w: float, dedup: list[dict[str, Any]]) -> float:
    floor = min(-4.0, threshold_w - 6.0)
    for r in dedup:
        if isinstance(mw := r.get("match_weight"), (int, float)) and math.isfinite(float(mw)):
            floor = min(floor, float(mw) - 1e-6)
    return floor


def _sample_round_ids(
    store: ProjectStore,
    req: ReviewRoundCreateRequest,
    cfg: dict[str, Any],
    model_ver: str,
    threshold_w: float,
    rr_id: str,
    prior_rounds: list[Any],
    prior_labels: list[Any],
    suspicious_uids: list[str],
    *,
    imported_labels: Iterable[Any] = (),
    holdout_rounds: Iterable[Any] = (),
    holdout_labels: Iterable[Any] = (),
) -> list[str]:
    round_seed = resolve_project_seed(cfg) + len(prior_rounds)
    _prune_completed_round_candidates(store, prior_rounds)
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        pool_src, cand_src = _resolve_active_pool_sources(con, store, model_ver)
        if not pool_src:
            return []
        pref_uid = preferred_uid_from_cfg(cfg)
        input_tables = resolve_input_tables(con, cfg)
        known_sources = known_sources_from_cfg(cfg, input_tables)
        single_source = is_single_source_cfg(cfg, input_tables)
        all_pair_rounds = [*prior_rounds, *holdout_rounds]
        frags = [
            f
            for pr in all_pair_rounds
            for item in (pr.record_ids_json or [])
            for f in candidate_uid_fragments(str(item), known_sources)
        ]
        known_uids = query_matching_uids(con, input_tables, list(dict.fromkeys(frags)), cfg=cfg) if frags else set()
        rp_cache: dict[str, set[tuple[str | None, str, str | None, str]]] = {}
        seen_uids = _collect_seen_uids(
            prior_rounds,
            prior_labels,
            known_sources=known_sources,
            known_uids=known_uids,
            single_source=single_source,
            store=store,
            con=con,
            preferred_uid=pref_uid,
            round_pairs_cache=rp_cache,
        )
        seen_pairs = _collect_seen_pairs(
            all_pair_rounds,
            [*prior_labels, *imported_labels, *holdout_labels],
            known_sources=known_sources,
            known_uids=known_uids,
            single_source=single_source,
            store=store,
            con=con,
            preferred_uid=pref_uid,
            round_pairs_cache=rp_cache,
        )
        if not single_source:
            seen_uids = {u for u in seen_uids if ":" in u}
        susp = sorted(set(suspicious_uids)) or None
        dedup, sample_ids = _run_active_cte_sample(
            con, pool_src, req, threshold_w, round_seed, seen_uids, seen_pairs, susp, pref_uid
        )
        if dedup:
            if not store.in_memory and cand_src:
                anchors = [
                    f"{r['source_dataset']}:{r['unique_id']}"
                    if r.get("source_dataset") and r["source_dataset"] != "default"
                    else str(r["unique_id"])
                    for r in dedup
                ]
                cand_min_w = _round_candidates_min_weight(threshold_w, dedup)
                materialize_round_candidates(
                    con,
                    cand_src,
                    anchors,
                    store.project_dir / "review" / f"round_{rr_id}_candidates.parquet",
                    min_weight=cand_min_w,
                    preferred_uid=pref_uid,
                )
            return sample_ids
        if isinstance(pool_src, list) and not seen_uids and not seen_pairs:
            return _fallback_raw_parquet_pairs(con, pool_src, pref_uid, req.sample_size)
        return []


def _model_order_key(mv: ModelVersion) -> tuple[datetime, int, int, str]:
    digits = str(mv.version or "").removeprefix("v")
    is_num = digits.isascii() and digits.isdigit()
    return (mv.created_at, 1 if is_num else 0, int(digits) if is_num else 0, str(mv.version or ""))


def _resolve_round_chain_model(session: Session, label_set_id: str, active_mv: ModelVersion) -> ModelVersion:
    stmt = (
        select(ReviewRound.model_out_version)
        .where(
            ReviewRound.label_set_id == label_set_id,
            ReviewRound.status != "aborted",
            ReviewRound.model_out_version.is_not(None),
        )
        .order_by(ReviewRound.finished_at.desc().nulls_last(), ReviewRound.started_at.desc(), ReviewRound.id.desc())
    )
    for out_ver in session.scalars(stmt):
        if out_ver and (cand := resolve_model_version(session, str(out_ver))) is not None:
            return cand if _model_order_key(cand) > _model_order_key(active_mv) else active_mv
    return active_mv


def _pool_prob_source_sql(con: Any, pool_src: Any) -> str | None:
    if isinstance(pool_src, list):
        if not pool_src:
            return None
        cols = {c.lower(): c for c in con.read_parquet(pool_src, union_by_name=True).columns}
        src_expr = f"read_parquet([{', '.join(sql_str(p) for p in pool_src)}], union_by_name=true)"
    elif isinstance(pool_src, str) and pool_src:
        cols = {str(r[0]).lower(): str(r[0]) for r in con.execute(f"DESCRIBE {escape_identifier(pool_src)}").fetchall()}
        src_expr = escape_identifier(pool_src)
    else:
        return None
    if "match_probability" in cols:
        return f"SELECT CAST({escape_identifier(cols['match_probability'])} AS DOUBLE) AS match_probability FROM {src_expr}"  # noqa: S608
    if "match_weight" in cols:
        q_mw = escape_identifier(cols["match_weight"])
        return f"SELECT 1.0 / (1.0 + pow(2.0, -CAST({q_mw} AS DOUBLE))) AS match_probability FROM {src_expr}"  # noqa: S608
    return None


def _compute_round_oasis_metrics(
    store: ProjectStore, model_ver: str, threshold_w: float
) -> OasisActiveInferenceMetrics | None:
    with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as con:
        pool_src, _ = _resolve_active_pool_sources(con, store, model_ver)
        if not (prob_sql := _pool_prob_source_sql(con, pool_src)):
            return None
        if not math.isfinite(float(threshold_w)):
            return None
        thr_p = 1.0 / (1.0 + math.pow(2.0, -max(-500.0, min(500.0, float(threshold_w)))))
        res = estimate_active_inference_metrics_duckdb(con, prob_sql, [], threshold_p=thr_p)
        if res["population_size"] <= 0.0:
            return None
        return OasisActiveInferenceMetrics(
            precision=res["precision"],
            recall=res["recall"],
            f1=res["f1"],
            tp=max(0.0, res["tp"]),
            fp=max(0.0, res["fp"]),
            fn=max(0.0, res["fn"]),
            total_matches=max(0.0, res["total_matches"]),
            sample_size=int(res["sample_size"]),
            population_size=int(res["population_size"]),
        )
    return None


@router.post("/review/rounds", response_model=ReviewRoundDetailResponse, dependencies=[Depends(verify_token)])
def create_review_round(
    req: ReviewRoundCreateRequest, store: ProjectStore = Depends(get_current_store)
) -> ReviewRoundDetailResponse:
    active_model = store.get_active_or_latest_model()
    if active_model is None:
        raise prob(
            status.HTTP_409_CONFLICT,
            "NO_TRAINED_MODEL",
            "No trained model version found. Train a model before starting a review round.",
            "Run EM training via POST /api/v1/training/run before creating a review round.",
        )
    rr_id = _uuid7_str()
    cfg = store.read_config()

    @with_db_retry()
    def _read_prior() -> tuple[ModelVersion, str, list[Any], list[Any], list[Any], list[Any], list[Any]]:
        with store.get_sqlite_session() as session:
            ls = session.get(LabelSet, req.label_set_id)
            if ls is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND, detail=f"LabelSet '{req.label_set_id}' not found"
                )
            chained_mv = _resolve_round_chain_model(session, req.label_set_id, active_model)
            rounds = list(
                session.execute(
                    select(ReviewRound.id, ReviewRound.record_ids_json, ReviewRound.status).where(
                        ReviewRound.label_set_id == req.label_set_id
                    )
                ).all()
            )
            labels = list(
                session.execute(
                    select(Label.src_l, Label.uid_l, Label.src_r, Label.uid_r)
                    .where(Label.label_set_id == req.label_set_id)
                    .distinct()
                ).all()
            )
            imp_ids = select(LabelSet.id).where(LabelSet.kind == "imported")
            imp_labels = list(
                session.execute(
                    select(Label.src_l, Label.uid_l, Label.src_r, Label.uid_r)
                    .where(Label.label_set_id.in_(imp_ids))
                    .distinct()
                ).all()
            )
            ho_ids = select(LabelSet.id).where(LabelSet.kind == "holdout")
            ho_rounds = list(
                session.execute(
                    select(ReviewRound.id, ReviewRound.record_ids_json, ReviewRound.status).where(
                        ReviewRound.label_set_id.in_(ho_ids)
                    )
                ).all()
            )
            ho_labels = list(
                session.execute(
                    select(Label.src_l, Label.uid_l, Label.src_r, Label.uid_r)
                    .where(Label.label_set_id.in_(ho_ids))
                    .distinct()
                ).all()
            )
            return chained_mv, str(ls.kind), rounds, labels, imp_labels, ho_rounds, ho_labels

    eff_mv, ls_kind, prior_rounds, prior_labels, imp_labels, ho_rounds, ho_labels = _read_prior()
    model_ver = eff_mv.version
    threshold_w = float(eff_mv.threshold_weight)
    suspicious_uids = _collect_suspicious_uids(eff_mv)
    if ls_kind == "holdout":
        raise prob(
            status.HTTP_409_CONFLICT,
            "HOLDOUT_ACTIVE_ROUND_FORBIDDEN",
            "Cannot create an unstratified active-learning round on a holdout label set.",
            "Use POST /api/v1/review/holdout-sample to generate a stratified 4-band holdout round, or select a 'human' label set.",
        )
    sample_ids = _sample_round_ids(
        store,
        req,
        cfg,
        model_ver,
        threshold_w,
        rr_id,
        prior_rounds,
        prior_labels,
        suspicious_uids,
        imported_labels=imp_labels,
        holdout_rounds=ho_rounds,
        holdout_labels=ho_labels,
    )
    if not sample_ids:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="No candidate pairs available in review pool for active learning round",
        )

    oasis_metrics = _compute_round_oasis_metrics(store, model_ver, threshold_w)

    @with_db_retry()
    def _save_round() -> ReviewRoundDetailResponse:
        with store.get_sqlite_session() as session:
            rr = ReviewRound(
                id=rr_id,
                label_set_id=req.label_set_id,
                model_in_version=model_ver,
                record_ids_json=sample_ids,
                started_at=datetime.now(UTC),
            )
            session.add(rr)
            session.commit()
            return ReviewRoundDetailResponse(
                id=rr.id,
                label_set_id=rr.label_set_id,
                label_set_kind=ls_kind,
                is_holdout=False,
                model_in_version=rr.model_in_version,
                labeled_count=0,
                record_ids=cast("list[str | int]", sample_ids),
                started_at=rr.started_at.isoformat(),
                oasis_metrics=oasis_metrics,
            )

    return _save_round()


def _holdout_round_annotation_counts(session: Session, rr: ReviewRound) -> tuple[int, int]:
    row = session.execute(
        text(
            "SELECT COUNT(*), COALESCE(SUM(CASE WHEN clerical_match_score IS NOT NULL THEN 1 ELSE 0 END), 0) FROM labels_current WHERE label_set_id = :lsid AND round_id = :rid"
        ),
        {"lsid": rr.label_set_id, "rid": rr.id},
    ).fetchone()
    return (int(row[0] or 0), int(row[1] or 0)) if row else (0, 0)


def _ensure_holdout_round_completable(session: Session, rr: ReviewRound, label_set_kind: str | None) -> None:
    if not is_holdout_round(rr, label_set_kind):
        return
    total_target = len(rr.record_ids_json or [])
    if total_target <= 0:
        return
    annotated, decided = _holdout_round_annotation_counts(session, rr)
    if annotated < total_target or decided < 1:
        raise prob(
            status.HTTP_409_CONFLICT,
            "HOLDOUT_INCOMPLETE",
            f"Cannot complete holdout round: {annotated} of {total_target} pairs annotated ({decided} decided).",
            "Annotate all sampled holdout pairs (with at least one Match or Non-Match decision) or abort the round.",
        )


@router.put(
    "/review/rounds/{round_id}/cursor", response_model=ReviewRoundDetailResponse, dependencies=[Depends(verify_token)]
)
def update_round_cursor(
    round_id: str, req: ReviewCursorUpdateRequest, store: ProjectStore = Depends(get_current_store)
) -> ReviewRoundDetailResponse:
    @with_db_retry()
    def _update() -> tuple[ReviewRoundDetailResponse, bool]:
        with store.get_sqlite_session() as session:
            if (rr := session.get(ReviewRound, round_id)) is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND, detail=f"Review round '{round_id}' not found"
                )
            ls = session.get(LabelSet, rr.label_set_id)
            if req.status == "completed":
                _ensure_holdout_round_completable(session, rr, ls.kind if ls else None)
            rr.current_index = req.current_index
            status_changed = bool(req.status and req.status != rr.status)
            if req.status:
                rr.status = req.status
                if req.status in ("completed", "aborted") and rr.finished_at is None:
                    rr.finished_at = datetime.now(UTC)
            session.add(rr)
            session.commit()
            if status_changed:
                invalidate_cache_sync("charts")
            resp = round_to_response(
                rr,
                labeled_count=round_labeled_counts(session, [rr.id], store=store).get(rr.id, 0),
                label_set_kind=ls.kind if ls else None,
            )
            return resp, bool(status_changed and req.status in ("completed", "ready_to_retrain"))

    resp, should_backup = _update()
    if should_backup:
        store.backup_sqlite()
    return resp


@router.post(
    "/review/rounds/{round_id}/retrain",
    response_model=JobSubmitResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(verify_token)],
)
def retrain_round(round_id: str, store: ProjectStore = Depends(get_current_store)) -> JobSubmitResponse:
    @with_db_retry()
    def _load_label_set_id() -> str:
        with store.get_sqlite_session() as session:
            if (rr := session.get(ReviewRound, round_id)) is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND, detail=f"Review round '{round_id}' not found"
                )
            ls = session.get(LabelSet, rr.label_set_id)
            if is_holdout_round(rr, ls.kind if ls is not None else None):
                raise prob(
                    status.HTTP_409_CONFLICT,
                    "HOLDOUT_RETRAIN_FORBIDDEN",
                    "Cannot retrain model using holdout evaluation dataset.",
                    "Use an active-learning ('human') review round to retrain the model; holdout sets are quarantined for unbiased evaluation.",
                )
            return rr.label_set_id

    label_set_id = _load_label_set_id()
    store.backup_sqlite()
    jm = review_hook("job_manager", job_manager)
    job_id = jm.submit_job(
        store=store,
        kind="retrain_round",
        params={"round_id": round_id, "label_set_id": label_set_id, "kind": "retrain_round"},
        runner=run_retrain_round_job,
    )
    return JobSubmitResponse(job_id=job_id, message="Round retrain job queued")


def _parse_holdout_sample_request(req: HoldoutSampleRequest | None) -> tuple[HoldoutSampleRequest, list[float], int]:
    eff = req or HoldoutSampleRequest()
    cuts = [float(x) for x in eff.cutpoints]
    if len(cuts) != 3 or not all(math.isfinite(c) for c in cuts) or not (cuts[0] < cuts[1] < cuts[2]):
        raise prob(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "INVALID_CUTPOINTS",
            f"Cutpoints must be 3 strictly ascending finite numbers, got {eff.cutpoints!r}.",
            "Provide 3 ascending cutpoints such as [-4.0, 0.0, 4.0].",
        )
    return eff, cuts, int(eff.n_per_band)


def _holdout_response_from_round(
    rr_resp: ReviewRoundDetailResponse, cuts: list[float], message: str
) -> HoldoutSampleDetailResponse:
    md = rr_resp.metrics_delta if isinstance(rr_resp.metrics_delta, Mapping) else {}
    raw_nh = md.get("N_h")
    raw_ns = md.get("n_sampled")
    nh = [int(x) for x in raw_nh if isinstance(x, (int, float))] if isinstance(raw_nh, list) else []
    ns = [int(x) for x in raw_ns if isinstance(x, (int, float))] if isinstance(raw_ns, list) else []
    return HoldoutSampleDetailResponse(
        status="ready",
        round_id=rr_resp.id,
        label_set_id=rr_resp.label_set_id,
        round=rr_resp,
        cutpoints=cuts,
        N_h=nh,
        n_sampled=ns,
        total_sampled=len(rr_resp.record_ids),
        message=message,
    )


def _norm_holdout_row_counts(raw: Any) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {}
    return {
        ck: int(v)
        for k, v in raw.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and (ck := canonical_source_name(str(k)).lower())
    }


def _holdout_round_matches(
    rr: ReviewRound,
    cuts: list[float],
    per_band: int,
    eff_seed: int,
    cur_bhash: str,
    mv_variants: set[str],
    cur_row_counts: Mapping[str, int] | None = None,
) -> bool:
    md = rr.metrics_delta_json if isinstance(rr.metrics_delta_json, Mapping) else {}
    if md.get("kind") != "holdout_4band" or not rr.record_ids_json or md.get("cutpoints") != cuts:
        return False
    if md.get("n_per_band") is not None and int(md["n_per_band"]) != per_band:
        return False
    if resolve_project_seed(override_seed=md.get("seed")) != eff_seed:
        return False
    if cur_bhash and md.get("blocking_hash") and str(md["blocking_hash"]) != cur_bhash:
        return False
    ho_counts = _norm_holdout_row_counts(md.get("source_row_counts"))
    if ho_counts and cur_row_counts and dict(cur_row_counts) != ho_counts:
        return False
    return not mv_variants or rr.model_in_version in mv_variants


@with_db_retry()
def _find_or_create_holdout_set_and_round(
    store: ProjectStore,
    eff_req: HoldoutSampleRequest,
    cuts: list[float],
    per_band: int,
    cur_bhash: str,
    eff_seed: int,
    cur_row_counts: Mapping[str, int] | None = None,
) -> tuple[str, ReviewRoundDetailResponse | None]:
    mv_variants = set(version_variants(eff_req.model_version)) if eff_req.model_version else set()
    with store.get_sqlite_session() as session:
        ho_sets = list(
            session.scalars(select(LabelSet).where(LabelSet.kind == "holdout").order_by(LabelSet.created_at.desc()))
        )
        ho_ids = [s.id for s in ho_sets]
        if not eff_req.force_resample and ho_ids:
            rounds = list(
                session.scalars(
                    select(ReviewRound)
                    .where(ReviewRound.label_set_id.in_(ho_ids), ReviewRound.status != "aborted")
                    .order_by(ReviewRound.started_at.desc())
                )
            )
            for rr in rounds:
                if _holdout_round_matches(rr, cuts, per_band, eff_seed, cur_bhash, mv_variants, cur_row_counts):
                    cnt = round_labeled_counts(session, [rr.id], store=store).get(rr.id, 0)
                    return str(rr.label_set_id), round_to_response(rr, labeled_count=cnt, label_set_kind="holdout")
        for cand_ls in ho_sets:
            has_rr = (
                session.scalar(select(ReviewRound.id).where(ReviewRound.label_set_id == cand_ls.id).limit(1))
                is not None
            )
            has_lbl = session.scalar(select(Label.id).where(Label.label_set_id == cand_ls.id).limit(1)) is not None
            if not has_rr and not has_lbl:
                return str(cand_ls.id), None
        ls = LabelSet(id=_uuid7_str(), name=eff_req.label_set_name, kind="holdout", created_at=datetime.now(UTC))
        session.add(ls)
        session.commit()
        return str(ls.id), None


def _ensure_holdout_pipeline_ready(cfg: Mapping[str, Any], mv: ModelVersion | None) -> None:
    sdict = mv.settings_json if mv is not None and isinstance(mv.settings_json, Mapping) else {}
    has_blocking = bool(cfg.get("blocking") or sdict.get("blocking_rules_to_generate_predictions"))
    has_comps = bool(cfg.get("comparisons") or sdict.get("comparisons"))
    if not has_blocking or not has_comps:
        raise prob(
            status.HTTP_409_CONFLICT,
            "MISSING_PIPELINE_CONFIG",
            "Blocking rules and comparisons are required to generate a holdout measuring sample.",
            "Configure blocking rules and comparisons in Match Settings before building the measuring dataset.",
        )


def _resolve_sync_holdout_sources(
    con: Any, store: ProjectStore, mv: ModelVersion | None, cfg: Mapping[str, Any], *, min_cutpoint: float = -4.0
) -> tuple[str, Any, Any | None]:
    if mv is None:
        return "", None, None
    bhash, bfiles, sfiles = discover_holdout_pair_files(con, store, mv, cfg)
    if bfiles and sfiles:
        return (bhash, bfiles, sfiles) if scored_files_cover_cutpoint(sfiles, min_cutpoint) else (bhash, None, None)
    raw_rules = cfg.get("blocking") or (mv.settings_json or {}).get("blocking_rules_to_generate_predictions") or []
    if not raw_rules and _nonempty_table(con, "scored_pairs"):
        b_tbl = "blocked_pairs" if _nonempty_table(con, "blocked_pairs") else None
        return bhash, b_tbl, "scored_pairs"
    return bhash, None, None


@router.post("/review/holdout-sample", response_model=HoldoutSampleDetailResponse, dependencies=[Depends(verify_token)])
def holdout_sample(
    req: Annotated[HoldoutSampleRequest | None, Body()] = None, store: ProjectStore = Depends(get_current_store)
) -> HoldoutSampleDetailResponse:
    eff_req, cuts, per_band = _parse_holdout_sample_request(req)
    cfg = store.read_config()
    eff_seed = resolve_project_seed(cfg, eff_req.seed)
    req_mv = eff_req.model_version.strip() if eff_req.model_version else None
    mv = store.get_active_or_latest_model(req_mv)
    if req_mv and mv is None:
        raise prob(
            status.HTTP_404_NOT_FOUND,
            "MODEL_NOT_FOUND",
            f"Model version '{req_mv}' not found.",
            "Specify an existing model version or omit model_version.",
        )
    with contextlib.closing(store.get_duckdb_cursor()) as con:
        if not resolve_input_tables(con, cfg):
            raise prob(
                status.HTTP_409_CONFLICT,
                "NO_INPUT_SOURCES",
                "No ingested source tables found in project.",
                "Ingest at least one dataset before building a measuring sample.",
            )
        cur_bhash, b_src, s_src = _resolve_sync_holdout_sources(con, store, mv, cfg, min_cutpoint=cuts[0])
        if s_src is None or mv is None:
            _ensure_holdout_pipeline_ready(cfg, mv)
        cur_row_counts = compute_source_row_counts(con, cfg, store)
        ls_id, existing = _find_or_create_holdout_set_and_round(
            store, eff_req, cuts, per_band, cur_bhash, eff_seed, cur_row_counts
        )
        if existing is not None:
            return _holdout_response_from_round(existing, cuts, "Reused existing holdout measuring sample")
        if s_src is not None and mv is not None:
            rr, _ = persist_holdout_sample_round(
                con,
                store,
                label_set_id=ls_id,
                model_version=mv.version,
                blocked_src=b_src,
                scored_src=s_src,
                cutpoints=cuts,
                n_per_band=per_band,
                seed=eff_seed,
                blocking_hash=cur_bhash,
            )
            invalidate_cache_sync("charts")
            rr_resp = round_to_response(rr, labeled_count=0, label_set_kind="holdout")
            return _holdout_response_from_round(rr_resp, cuts, "Holdout measuring sample ready")
    job_params: dict[str, Any] = {
        "label_set_id": ls_id,
        "cutpoints": cuts,
        "n_per_band": per_band,
        "seed": eff_seed,
        "model_version": eff_req.model_version,
    }
    jm = review_hook("job_manager", job_manager)
    job_id = jm.submit_job(store=store, kind="benchmark", params=job_params, runner=run_holdout_benchmark_job)
    return HoldoutSampleDetailResponse(
        status="queued", job_id=job_id, label_set_id=ls_id, cutpoints=cuts, message="Holdout benchmark job queued"
    )
