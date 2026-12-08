"""Active-learning round pool discovery, CTE sampling, and OASIS round telemetry helpers."""

from __future__ import annotations

import contextlib
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq

from fused_engine.api.routers.review_common import (
    candidate_uid_fragments,
    is_single_source_cfg,
    known_sources_from_cfg,
    load_round_candidate_pairs,
    query_matching_uids,
    review_hook,
    split_anchor_source_uid,
    split_pair_id,
)
from fused_engine.review import materialize_round_candidates, sample_review_batch_cte
from fused_engine.sqlutil import (
    escape_identifier,
    is_valid_parquet,
    preferred_uid_from_cfg,
    resolve_input_tables,
    resolve_pair_id_col,
    resolve_project_seed,
    table_exists,
)
from fused_engine.storage.models import ModelVersion, version_variants
from fused_engine.storage.store import ProjectStore, find_pool_parquets, find_scored_parquets

if TYPE_CHECKING:
    from collections.abc import Iterable

    from fused_engine.api.deps import DuckCon
    from fused_engine.schemas import ReviewRoundCreateRequest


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
    con: DuckCon | None,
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
    con: DuckCon | None = None,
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


def _nonempty_table(con: DuckCon, name: str) -> bool:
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
    con: DuckCon | None = None,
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


def _resolve_active_pool_sources(con: DuckCon, store: ProjectStore, model_ver: str) -> tuple[Any, Any]:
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


def _fallback_raw_parquet_pairs(con: DuckCon, pool_src: list[str], pref_uid: str | None, limit_n: int) -> list[str]:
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
        f"SELECT {sl_sql}, CAST({id_l} AS VARCHAR), {sr_sql}, CAST({id_r} AS VARCHAR) FROM read_parquet(?, union_by_name=true) ORDER BY 2 ASC, 4 ASC, 1 ASC, 3 ASC LIMIT ?",  # noqa: S608
        [pool_src, limit_n],
    ).fetchall()
    return [_format_round_pair_id(r[0], r[1], r[2], r[3]) for r in rows]


def _run_active_cte_sample(
    con: DuckCon,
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
