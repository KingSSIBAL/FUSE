"""Active-learning round pool discovery, CTE sampling, and OASIS round telemetry helpers."""

from __future__ import annotations

import contextlib
import math
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pyarrow as pa
import pyarrow.parquet as pq
from fastapi import status

from fused_engine.api.deps import prob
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
from fused_engine.review import (
    compute_oasis_f1_propensities_duckdb,
    materialize_round_candidates,
    sample_review_batch_cte,
)
from fused_engine.sqlutil import (
    escape_identifier,
    is_valid_parquet,
    match_weight_to_probability,
    preferred_uid_from_cfg,
    resolve_input_tables,
    resolve_pair_id_col,
    resolve_project_seed,
    sql_str,
    table_exists,
)
from fused_engine.storage.models import ModelVersion, version_variants
from fused_engine.storage.store import ProjectStore, find_pool_parquets, find_scored_parquets

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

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


@dataclass(frozen=True)
class _PoolSourceMeta:
    src_expr: str
    cols: tuple[str, ...]
    uid_l: str
    uid_r: str
    src_l_expr: str
    src_r_expr: str
    mw_expr: str
    mp_expr: str
    has_scores: bool


def _pool_score_exprs(col_map: Mapping[str, str]) -> tuple[str, str, bool]:
    has_mw = "match_weight" in col_map
    has_mp = "match_probability" in col_map
    if not has_mw and not has_mp:
        return "CAST(NULL AS DOUBLE)", "CAST(NULL AS DOUBLE)", False
    if has_mw:
        mw_d = f"CAST({escape_identifier(col_map['match_weight'])} AS DOUBLE)"
        sigmoid_sql = (
            f"CASE WHEN {mw_d} >= 0.0 THEN 1.0 / (1.0 + pow(2.0, -LEAST(500.0, {mw_d}))) "
            f"ELSE pow(2.0, GREATEST(-500.0, {mw_d})) / (1.0 + pow(2.0, GREATEST(-500.0, {mw_d}))) END"
        )
        if has_mp:
            mp_d = f"CAST({escape_identifier(col_map['match_probability'])} AS DOUBLE)"
            return mw_d, f"COALESCE({mp_d}, {sigmoid_sql})", True
        return mw_d, sigmoid_sql, True
    mp_d = f"CAST({escape_identifier(col_map['match_probability'])} AS DOUBLE)"
    mw_from_mp = (
        f"CASE WHEN {mp_d} > 0.0 AND {mp_d} < 1.0 THEN log2({mp_d} / (1.0 - {mp_d})) "
        f"WHEN {mp_d} >= 1.0 THEN 500.0 ELSE -500.0 END"
    )
    return mw_from_mp, mp_d, True


def _describe_pool_source(con: DuckCon, pool_src: Any, preferred_uid: str | None = None) -> _PoolSourceMeta | None:
    if isinstance(pool_src, list):
        if not pool_src:
            return None
        col_list = list(con.read_parquet(pool_src, union_by_name=True).columns)
        src_expr = f"read_parquet([{', '.join(sql_str(p) for p in pool_src)}], union_by_name=true)"
    elif isinstance(pool_src, str) and pool_src:
        col_list = [str(r[0]) for r in con.execute(f"DESCRIBE {escape_identifier(pool_src)}").fetchall()]
        src_expr = escape_identifier(pool_src)
    else:
        return None
    col_map = {c.lower(): c for c in col_list}
    uid_l = resolve_pair_id_col(col_list, "l", preferred_uid=preferred_uid, default="unique_id_l") or "unique_id_l"
    uid_r = resolve_pair_id_col(col_list, "r", preferred_uid=preferred_uid, default="unique_id_r") or "unique_id_r"
    if uid_l.lower() not in col_map or uid_r.lower() not in col_map:
        return None
    src_l_expr = (
        f"COALESCE(CAST({escape_identifier(col_map['source_dataset_l'])} AS VARCHAR), 'default')"
        if "source_dataset_l" in col_map
        else "'default'"
    )
    src_r_expr = (
        f"COALESCE(CAST({escape_identifier(col_map['source_dataset_r'])} AS VARCHAR), 'default')"
        if "source_dataset_r" in col_map
        else "'default'"
    )
    mw_expr, mp_expr, has_scores = _pool_score_exprs(col_map)
    return _PoolSourceMeta(
        src_expr=src_expr,
        cols=tuple(col_list),
        uid_l=col_map[uid_l.lower()],
        uid_r=col_map[uid_r.lower()],
        src_l_expr=src_l_expr,
        src_r_expr=src_r_expr,
        mw_expr=mw_expr,
        mp_expr=mp_expr,
        has_scores=has_scores,
    )


def _norm_src_sql(src_expr: str) -> str:
    if src_expr.strip() == "'default'":
        return "'default'"
    return f"COALESCE(NULLIF(regexp_replace(LOWER(TRIM(COALESCE(CAST({src_expr} AS VARCHAR), ''))), '^(?:norm_|src_|input_)+', ''), ''), 'default')"


def _extract_ltt_clerical_band(cfg: Mapping[str, Any]) -> tuple[float, float] | None:
    ltt = cfg.get("ltt")
    if not isinstance(ltt, Mapping) or ltt.get("enabled") is False:
        return None
    raw_lo = ltt.get("lower_threshold") if ltt.get("lower_threshold") is not None else ltt.get("tau_lo")
    raw_hi = ltt.get("upper_threshold") if ltt.get("upper_threshold") is not None else ltt.get("tau_hi")
    if isinstance(raw_lo, bool) or isinstance(raw_hi, bool):
        return None
    if not isinstance(raw_lo, (int, float)) or not isinstance(raw_hi, (int, float)):
        return None
    tau_lo, tau_hi = float(raw_lo), float(raw_hi)
    if not (math.isfinite(tau_lo) and math.isfinite(tau_hi)) or not (0.0 <= tau_lo < tau_hi <= 1.0):
        return None
    return tau_lo, tau_hi


def _raise_ltt_clerical_empty(tau_lo: float, tau_hi: float) -> None:
    raise prob(
        status.HTTP_422_UNPROCESSABLE_CONTENT,
        "LTT_CLERICAL_ZONE_EMPTY",
        f"No candidate pairs remain in the LTT clerical zone ({tau_lo:.4f} < match_probability < {tau_hi:.4f}).",
        "Disable ltt_clerical_only or re-certify LTT thresholds to sample pairs outside the clerical band.",
    )


@contextlib.contextmanager
def _ltt_filtered_pool_source(
    con: DuckCon, pool_src: Any, band: tuple[float, float] | None, pref_uid: str | None
) -> Iterator[Any]:
    if band is None:
        yield pool_src
        return
    tau_lo, tau_hi = band
    meta = _describe_pool_source(con, pool_src, preferred_uid=pref_uid)
    if meta is None or not meta.has_scores:
        _raise_ltt_clerical_empty(tau_lo, tau_hi)
        return
    view_name = f"_fuse_ltt_clr_{uuid.uuid4().hex[:10]}"
    q_view = escape_identifier(view_name)
    cols_sql = ", ".join(escape_identifier(c) for c in meta.cols)
    p_expr = f"LEAST(1.0, GREATEST(0.0, CAST({meta.mp_expr} AS DOUBLE)))"
    con.execute(
        f"CREATE OR REPLACE TEMP VIEW {q_view} AS "  # noqa: S608
        f"SELECT {cols_sql} FROM {meta.src_expr} "
        f"WHERE ({meta.mp_expr}) IS NOT NULL AND isfinite(CAST({meta.mp_expr} AS DOUBLE)) "
        f"AND {p_expr} > {tau_lo!r} AND {p_expr} < {tau_hi!r}"
    )
    try:
        if con.execute(f"SELECT 1 FROM {q_view} LIMIT 1").fetchone() is None:  # noqa: S608
            _raise_ltt_clerical_empty(tau_lo, tau_hi)
        yield view_name
    finally:
        with contextlib.suppress(Exception):
            con.execute(f"DROP VIEW IF EXISTS {q_view}")


@contextlib.contextmanager
def _register_oasis_seen_uids(con: DuckCon, seen_uids: set[str]) -> Iterator[tuple[str | None, bool, bool]]:
    if not seen_uids:
        yield None, False, False
        return
    entries: list[tuple[str, str, bool]] = []
    seen_k: set[tuple[str, str, bool]] = set()
    for raw in seen_uids:
        s = str(raw)
        if ":" in s:
            pfx, rest = s.split(":", 1)
            key = (f"{_canon_batch_src(pfx)}:{rest}", s, True)
        else:
            key = (s, s, False)
        if key not in seen_k:
            seen_k.add(key)
            entries.append(key)
    tbl = f"_fuse_os_uids_{uuid.uuid4().hex[:10]}"
    con.register(
        tbl,
        pa.table(
            {
                "tok": pa.array([e[0] for e in entries], type=pa.string()),
                "raw_tok": pa.array([e[1] for e in entries], type=pa.string()),
                "is_comp": pa.array([e[2] for e in entries], type=pa.bool_()),
            }
        ),
    )
    try:
        yield tbl, any(not e[2] for e in entries), any(e[2] for e in entries)
    finally:
        with contextlib.suppress(Exception):
            con.unregister(tbl)


def _oasis_endpoint_seen_sql(uid_meta: tuple[str | None, bool, bool], uid_col: str, ns_col: str) -> str | None:
    tbl, has_plain, has_comp = uid_meta
    if tbl is None:
        return None
    q_tbl = escape_identifier(tbl)
    clauses: list[str] = []
    if has_plain:
        clauses.append(f"{uid_col} IN (SELECT tok FROM {q_tbl} WHERE NOT is_comp)")  # noqa: S608
    if has_comp:
        clauses.append(
            f"({uid_col} IN (SELECT raw_tok FROM {q_tbl} WHERE is_comp) "  # noqa: S608
            f"OR ({ns_col} || ':' || {uid_col}) IN (SELECT tok FROM {q_tbl} WHERE is_comp))"
        )
    return "(" + " OR ".join(clauses) + ")" if clauses else None


@contextlib.contextmanager
def _register_oasis_seen_pairs(con: DuckCon, seen_pairs: list[tuple[str, str, str, str]]) -> Iterator[str | None]:
    if not seen_pairs:
        yield None
        return
    canon: list[tuple[str, str, str, str]] = []
    seen_k: set[tuple[str, str, str, str]] = set()
    for sl, ul, sr, ur in seen_pairs:
        s1, u1, s2, u2 = _canon_batch_src(sl), str(ul), _canon_batch_src(sr), str(ur)
        key = (s1, u1, s2, u2) if (s1, u1) <= (s2, u2) else (s2, u2, s1, u1)
        if key not in seen_k:
            seen_k.add(key)
            canon.append(key)
    tbl = f"_fuse_os_pairs_{uuid.uuid4().hex[:10]}"
    con.register(
        tbl,
        pa.table(
            {
                "s1": pa.array([r[0] for r in canon], type=pa.string()),
                "u1": pa.array([r[1] for r in canon], type=pa.string()),
                "s2": pa.array([r[2] for r in canon], type=pa.string()),
                "u2": pa.array([r[3] for r in canon], type=pa.string()),
            }
        ),
    )
    try:
        yield tbl
    finally:
        with contextlib.suppress(Exception):
            con.unregister(tbl)


def _oasis_pair_excl_sql(pair_tbl: str | None) -> str:
    if pair_tbl is None:
        return ""
    q_sp = escape_identifier(pair_tbl)
    m1 = (
        "(u_l = sp.u1 AND u_r = sp.u2 "
        "AND (sp.s1 = 'default' OR ns_l = 'default' OR ns_l = sp.s1) "
        "AND (sp.s2 = 'default' OR ns_r = 'default' OR ns_r = sp.s2))"
    )
    m2 = (
        "(u_l = sp.u2 AND u_r = sp.u1 "
        "AND (sp.s2 = 'default' OR ns_l = 'default' OR ns_l = sp.s2) "
        "AND (sp.s1 = 'default' OR ns_r = 'default' OR ns_r = sp.s1))"
    )
    return f" AND NOT EXISTS (SELECT 1 FROM {q_sp} sp WHERE {m1} OR {m2})"  # noqa: S608


def _sample_oasis_pass(
    con: DuckCon,
    meta: _PoolSourceMeta,
    limit_n: int,
    thr_p: float,
    round_seed: int,
    seen_uids: set[str],
    seen_pairs: list[tuple[str, str, str, str]],
) -> list[dict[str, Any]] | None:
    if limit_n <= 0:
        return []
    cand_tbl = f"_fuse_oasis_cand_{uuid.uuid4().hex[:10]}"
    q_cand = escape_identifier(cand_tbl)
    q_uid_l, q_uid_r = escape_identifier(meta.uid_l), escape_identifier(meta.uid_r)
    ns_l_sql, ns_r_sql = _norm_src_sql(meta.src_l_expr), _norm_src_sql(meta.src_r_expr)
    prop_tbl: str | None = None
    try:
        with (
            _register_oasis_seen_uids(con, seen_uids) as uid_meta,
            _register_oasis_seen_pairs(con, seen_pairs) as pair_tbl,
        ):
            l_seen = _oasis_endpoint_seen_sql(uid_meta, "u_l", "ns_l")
            r_seen = _oasis_endpoint_seen_sql(uid_meta, "u_r", "ns_r")
            uid_excl = f" AND NOT ({l_seen} AND {r_seen})" if (l_seen and r_seen) else ""
            pair_excl = _oasis_pair_excl_sql(pair_tbl)
            ord_cond = "(ns_l < ns_r OR (ns_l = ns_r AND u_l <= u_r))"
            con.execute(
                f"CREATE OR REPLACE TEMP TABLE {q_cand} AS "  # noqa: S608
                f"WITH raw_p AS ("
                f"  SELECT CAST({q_uid_l} AS VARCHAR) AS u_l, {meta.src_l_expr} AS s_l, {ns_l_sql} AS ns_l, "
                f"         CAST({q_uid_r} AS VARCHAR) AS u_r, {meta.src_r_expr} AS s_r, {ns_r_sql} AS ns_r, "
                f"         CAST({meta.mw_expr} AS DOUBLE) AS match_weight, "
                f"         LEAST(1.0, GREATEST(0.0, CAST({meta.mp_expr} AS DOUBLE))) AS match_probability "
                f"  FROM {meta.src_expr} "
                f"  WHERE (CAST({q_uid_l} AS VARCHAR) != CAST({q_uid_r} AS VARCHAR) OR {meta.src_l_expr} != {meta.src_r_expr}) "
                f"    AND ({meta.mp_expr}) IS NOT NULL AND isfinite(CAST({meta.mp_expr} AS DOUBLE)) "
                f"    AND ({meta.mw_expr}) IS NOT NULL AND isfinite(CAST({meta.mw_expr} AS DOUBLE))"
                f"), dedup_p AS ("
                f"  SELECT u_l, s_l, ns_l, u_r, s_r, ns_r, match_weight, match_probability "
                f"  FROM raw_p WHERE TRUE{uid_excl}{pair_excl} "
                f"  QUALIFY ROW_NUMBER() OVER ("
                f"    PARTITION BY CASE WHEN {ord_cond} THEN ns_l ELSE ns_r END, "
                f"                 CASE WHEN {ord_cond} THEN u_l ELSE u_r END, "
                f"                 CASE WHEN {ord_cond} THEN ns_r ELSE ns_l END, "
                f"                 CASE WHEN {ord_cond} THEN u_r ELSE u_l END "
                f"    ORDER BY match_probability DESC, s_l ASC, u_l ASC, s_r ASC, u_r ASC"
                f"  ) = 1"
                f") "
                f"SELECT ROW_NUMBER() OVER (ORDER BY s_l ASC, u_l ASC, s_r ASC, u_r ASC) - 1 AS row_idx, "
                f"       u_l AS unique_id, s_l AS source_dataset, u_r AS best_candidate_id, s_r AS best_candidate_src, "
                f"       match_weight, match_probability "
                f"FROM dedup_p"
            )
        cnt_row = con.execute(f"SELECT COUNT(*)::BIGINT FROM {q_cand}").fetchone()  # noqa: S608
        if not cnt_row or int(cnt_row[0] or 0) == 0:
            return None if (not seen_uids and not seen_pairs) else []
        prop_tbl, n_valid = compute_oasis_f1_propensities_duckdb(
            con,
            f"SELECT row_idx, match_probability FROM {q_cand}",  # noqa: S608
            prob_col="match_probability",
            threshold_p=thr_p,
            order_by="row_idx ASC",
        )
        if n_valid <= 0:
            return None
        q_prop = escape_identifier(prop_tbl)
        u_expr = (
            f"((CAST((hash(c.source_dataset, c.unique_id, c.best_candidate_src, c.best_candidate_id, "
            f"CAST({int(round_seed)} AS BIGINT)) & CAST(9007199254740991 AS UBIGINT)) AS DOUBLE) + 0.5) / 9007199254740992.0)"
        )
        sampled = (
            con.sql(
                f"SELECT c.unique_id, c.source_dataset, c.best_candidate_id, c.best_candidate_src, "  # noqa: S608
                f"       c.match_weight, c.match_probability, 'oasis' AS stratum, p.propensity AS oasis_propensity "
                f"FROM {q_cand} c JOIN {q_prop} p ON p.row_idx = c.row_idx "
                f"WHERE p.propensity > 0.0 AND isfinite(p.propensity) "
                f"ORDER BY (-ln({u_expr}) / p.propensity) ASC, c.row_idx ASC "
                f"LIMIT {int(limit_n)}"
            )
            .to_arrow_table()
            .to_pylist()
        )
        return cast("list[dict[str, Any]]", sampled)
    finally:
        for t in (cand_tbl, prop_tbl):
            if t:
                with contextlib.suppress(Exception):
                    con.execute(f"DROP TABLE IF EXISTS {escape_identifier(t)}")


def _run_active_oasis_sample(
    con: DuckCon,
    pool_src: Any,
    req: ReviewRoundCreateRequest,
    threshold_w: float,
    round_seed: int,
    seen_uids: set[str],
    seen_pairs: list[tuple[str, str, str, str]],
    pref_uid: str | None,
) -> tuple[list[dict[str, Any]], list[str]] | None:
    if not math.isfinite(float(threshold_w)):
        return None
    meta = _describe_pool_source(con, pool_src, preferred_uid=pref_uid)
    if meta is None or not meta.has_scores:
        return None
    thr_p = match_weight_to_probability(float(threshold_w))
    batch = _sample_oasis_pass(con, meta, req.sample_size, thr_p, round_seed, seen_uids, seen_pairs)
    if batch is None:
        return None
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
    extra = _sample_oasis_pass(con, meta, req.sample_size - len(dedup), thr_p, round_seed, set(), extra_seen)
    return dedup_and_format_batch([*dedup, *(extra or [])], req.sample_size) if extra else (dedup, sample_ids)


def _select_round_batch(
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
    if req.sampling_strategy == "oasis":
        oasis_res = _run_active_oasis_sample(
            con, pool_src, req, threshold_w, round_seed, seen_uids, seen_pairs, pref_uid
        )
        if oasis_res is not None:
            return oasis_res
    return _run_active_cte_sample(con, pool_src, req, threshold_w, round_seed, seen_uids, seen_pairs, susp, pref_uid)


def _round_candidates_min_weight(threshold_w: float, dedup: list[dict[str, Any]]) -> float:
    floor = min(-4.0, threshold_w - 6.0)
    for r in dedup:
        if isinstance(mw := r.get("match_weight"), (int, float)) and math.isfinite(float(mw)):
            floor = min(floor, float(mw) - 1e-6)
    return floor


def _materialize_round_candidates_safe(
    con: DuckCon,
    store: ProjectStore,
    cand_src: Any,
    dedup: list[dict[str, Any]],
    threshold_w: float,
    rr_id: str,
    pref_uid: str | None,
) -> None:
    if store.in_memory or not cand_src:
        return
    cand_meta = _describe_pool_source(con, cand_src, preferred_uid=pref_uid)
    if cand_meta is not None and not any(c.lower() == "match_weight" for c in cand_meta.cols):
        return
    anchors = [
        f"{r['source_dataset']}:{r['unique_id']}"
        if r.get("source_dataset") and r["source_dataset"] != "default"
        else str(r["unique_id"])
        for r in dedup
    ]
    materialize_round_candidates(
        con,
        cand_src,
        anchors,
        store.project_dir / "review" / f"round_{rr_id}_candidates.parquet",
        min_weight=_round_candidates_min_weight(threshold_w, dedup),
        preferred_uid=pref_uid,
    )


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
        ltt_band = _extract_ltt_clerical_band(cfg) if req.ltt_clerical_only else None
        with _ltt_filtered_pool_source(con, pool_src, ltt_band, pref_uid) as eff_pool_src:
            dedup, sample_ids = _select_round_batch(
                con, eff_pool_src, req, threshold_w, round_seed, seen_uids, seen_pairs, susp, pref_uid
            )
        if dedup:
            _materialize_round_candidates_safe(con, store, cand_src, dedup, threshold_w, rr_id, pref_uid)
            return sample_ids
        if ltt_band is not None:
            _raise_ltt_clerical_empty(ltt_band[0], ltt_band[1])
        if isinstance(pool_src, list) and not seen_uids and not seen_pairs:
            return _fallback_raw_parquet_pairs(con, pool_src, pref_uid, req.sample_size)
        return []
