"""Human Must-Link / Cannot-Link constraint resolution and holdout quarantine for clustering."""

from __future__ import annotations

import contextlib
import uuid
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from sqlalchemy import select, text

from fused_engine import sqlutil as su
from fused_engine.cluster.incremental import _strip_src_pfx
from fused_engine.storage.models import LabelSet, ReviewRound

if TYPE_CHECKING:
    import duckdb

    from fused_engine.schemas import JobContext


def _parse_holdout_pair_token(raw_tok: str, known_srcs: set[str]) -> tuple[str, str, str, str] | None:
    is_triple = ":::" in raw_tok
    p = raw_tok.split(":::", 3) if is_triple else raw_tok.split(":")
    if len(p) == 4 and p[1] and p[3]:
        return (p[0] or "default", p[1], p[2] or "default", p[3])
    if not is_triple and len(p) == 2 and p[0] and p[1] and p[0].lower() not in known_srcs:
        return ("default", p[0], "default", p[1])
    return None


def _collect_holdout_round_quarantine(
    session: Any, ho_ls_ids: set[str], known_srcs: set[str]
) -> tuple[set[str], list[tuple[str, str, str, str]]]:
    ho_rids: set[str] = set()
    tok_pairs: list[tuple[str, str, str, str]] = []
    for rr in session.scalars(select(ReviewRound)).all():
        md = rr.metrics_delta_json if isinstance(rr.metrics_delta_json, Mapping) else {}
        if rr.label_set_id not in ho_ls_ids and md.get("kind") != "holdout_4band":
            continue
        ho_rids.add(str(rr.id))
        if rr.status == "aborted":
            continue
        pb = md.get("pair_band")
        for tok in [*(rr.record_ids_json or ()), *(pb.keys() if isinstance(pb, Mapping) else ())]:
            if parsed := _parse_holdout_pair_token(str(tok), known_srcs):
                tok_pairs.append(parsed)
    return ho_rids, tok_pairs


def _load_mlcl_label_rows(store: Any, known_srcs: set[str]) -> list[tuple[str, str, str, str, float, bool]]:
    if store is None or not hasattr(store, "get_sqlite_session"):
        return []
    with store.get_sqlite_session() as session:
        raw_rows = session.execute(
            text(
                "SELECT lc.src_l, lc.uid_l, lc.src_r, lc.uid_r, lc.clerical_match_score, "
                "LOWER(COALESCE(ls.kind, '')) AS ls_kind, lc.round_id "
                "FROM labels_current lc JOIN label_sets ls ON ls.id = lc.label_set_id "
                "WHERE lc.clerical_match_score IN (0.0, 1.0) "
                "ORDER BY lc.created_at DESC, lc.id DESC"
            )
        ).all()
        if not raw_rows:
            return []
        ho_ls_ids = {
            str(ls_id)
            for ls_id in session.scalars(select(LabelSet.id).where(text("LOWER(COALESCE(kind, '')) = 'holdout'"))).all()
        }
        ho_rids, tok_pairs = _collect_holdout_round_quarantine(session, ho_ls_ids, known_srcs)
        ho_lbl_rows = session.execute(
            text(
                "SELECT lc.src_l, lc.uid_l, lc.src_r, lc.uid_r, lc.round_id, LOWER(COALESCE(ls.kind, '')) "
                "FROM labels_current lc JOIN label_sets ls ON ls.id = lc.label_set_id "
                "WHERE LOWER(COALESCE(ls.kind, '')) = 'holdout' OR lc.round_id IS NOT NULL"
            )
        ).all()
    out = [
        (
            str(sl or ""),
            str(ul or ""),
            str(sr or ""),
            str(ur or ""),
            float(sc_v),
            str(lk) == "holdout" or (rid is not None and str(rid) in ho_rids),
        )
        for sl, ul, sr, ur, sc_v, lk, rid in raw_rows
    ]
    for sl, ul, sr, ur, rid, lk in ho_lbl_rows:
        if str(lk) == "holdout" or (rid is not None and str(rid) in ho_rids):
            out.append((str(sl or ""), str(ul or ""), str(sr or ""), str(ur or ""), -1.0, True))
    out.extend((sl, ul, sr, ur, -1.0, True) for sl, ul, sr, ur in tok_pairs)
    return out


def _canon_label_endpoint(uid: str, src: str, eff_canon: Mapping[str, str], *, has_ms: bool) -> tuple[str, str]:
    raw_s = _strip_src_pfx(src.strip())
    canon_s = eff_canon.get(raw_s.lower(), raw_s) if (raw_s and raw_s.lower() != "default") else ""
    u = uid.strip()
    if ":" in u:
        pfx, rest = u.split(":", 1)
        p_clean = _strip_src_pfx(pfx.strip())
        p_canon = eff_canon.get(p_clean.lower(), p_clean)
        if canon_s and p_canon.lower() == canon_s.lower():
            u = rest
        elif not canon_s and p_clean.lower() in eff_canon:
            canon_s, u = eff_canon[p_clean.lower()], rest
    key = f"{canon_s}:{u}" if (has_ms and canon_s) else u
    return key, canon_s.lower()


def _split_mlcl_pairs(
    rows: Sequence[tuple[str, str, str, str, float, bool]],
    eff_canon: Mapping[str, str],
    *,
    has_ms: bool,
    require_cross_src: bool,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    parsed = [
        (
            *_canon_label_endpoint(ul, sl, eff_canon, has_ms=has_ms),
            *_canon_label_endpoint(ur, sr, eff_canon, has_ms=has_ms),
            sc_v,
            is_ho,
        )
        for sl, ul, sr, ur, sc_v, is_ho in rows
    ]
    ho_pairs = {(kl, kr) if kl <= kr else (kr, kl) for kl, _, kr, _, _, is_ho in parsed if is_ho}
    seen: set[tuple[str, str]] = set()
    cl_pairs: list[tuple[str, str]] = []
    ml_pairs: list[tuple[str, str]] = []
    for kl, sl, kr, sr, sc_v, is_ho in parsed:
        pair = (kl, kr) if kl <= kr else (kr, kl)
        if is_ho or kl == kr or pair in ho_pairs or pair in seen:
            continue
        seen.add(pair)
        if sc_v == 0.0:
            cl_pairs.append(pair)
        elif sc_v == 1.0 and (not require_cross_src or (sl != sr and bool(sl) and bool(sr))):
            ml_pairs.append(pair)
    return cl_pairs, ml_pairs


def resolve_store_mlcl_pairs(
    store: Any, eff_canon: Mapping[str, str], *, has_ms: bool, use_sbl: bool, eff_cfg: Mapping[str, Any] | None
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    known_srcs = {k.lower() for k in eff_canon} | {v.lower() for v in eff_canon.values()} | {"default"}
    if store is None or not (rows := _load_mlcl_label_rows(store, known_srcs)):
        return [], []
    require_cross = has_ms and (
        use_sbl or su.normalize_link_mode((eff_cfg or {}).get("link_mode"), default="") in ("link", "link_only")
    )
    return _split_mlcl_pairs(rows, eff_canon, has_ms=has_ms, require_cross_src=require_cross)


def _resolve_human_mlcl_pairs(
    ctx: JobContext | None,
    eff_canon: Mapping[str, str],
    *,
    has_ms: bool,
    use_sbl: bool,
    eff_cfg: Mapping[str, Any] | None,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    return resolve_store_mlcl_pairs(
        ctx.store if ctx is not None else None, eff_canon, has_ms=has_ms, use_sbl=use_sbl, eff_cfg=eff_cfg
    )


def _apply_human_mlcl_constraints(
    con: duckdb.DuckDBPyConnection,
    ctx: JobContext | None,
    all_nodes_sql: str | None,
    eff_canon: Mapping[str, str],
    threshold_match_weight: float,
    *,
    has_ms: bool,
    use_sbl: bool,
    eff_cfg: Mapping[str, Any] | None,
) -> None:
    cl_pairs, ml_pairs = _resolve_human_mlcl_pairs(ctx, eff_canon, has_ms=has_ms, use_sbl=use_sbl, eff_cfg=eff_cfg)
    del_pairs = cl_pairs + ml_pairs
    if not del_pairs:
        return
    raw_con = getattr(con, "_raw", getattr(con, "_cursor", con))
    tok = uuid.uuid4().hex[:8]
    del_tbl, ml_tbl = f"_fused_mlcl_del_{tok}", f"_fused_mlcl_ml_{tok}"
    raw_con.register(
        del_tbl,
        pa.table(
            {
                "u": pa.array([u for u, _ in del_pairs], type=pa.string()),
                "v": pa.array([v for _, v in del_pairs], type=pa.string()),
            }
        ),
    )
    if ml_pairs and all_nodes_sql:
        raw_con.register(
            ml_tbl,
            pa.table(
                {
                    "u": pa.array([u for u, _ in ml_pairs], type=pa.string()),
                    "v": pa.array([v for _, v in ml_pairs], type=pa.string()),
                }
            ),
        )
    try:
        con.execute(
            f'DELETE FROM _fused_clustering_edges e WHERE EXISTS (SELECT 1 FROM "{del_tbl}" c '  # noqa: S608
            "WHERE LEAST(CAST(e.unique_id_l AS VARCHAR), CAST(e.unique_id_r AS VARCHAR)) = c.u "
            "AND GREATEST(CAST(e.unique_id_l AS VARCHAR), CAST(e.unique_id_r AS VARCHAR)) = c.v)"
        )
        if ml_pairs and all_nodes_sql:
            edge_types = {
                str(r[0]).lower(): str(r[1]) for r in con.execute("DESCRIBE _fused_clustering_edges").fetchall()
            }
            lt, rt = edge_types.get("unique_id_l", "VARCHAR"), edge_types.get("unique_id_r", "VARCHAR")
            max_row = con.execute("SELECT COALESCE(MAX(match_weight), 0.0) FROM _fused_clustering_edges").fetchone()
            max_w = float(max_row[0] or 0.0) if max_row else 0.0
            tau = float(threshold_match_weight)
            ml_w = max(tau, 2.0 * max_w - tau, 0.0) + 1e5
            con.execute(
                "INSERT INTO _fused_clustering_edges (unique_id_l, unique_id_r, match_weight, match_probability) "  # noqa: S608
                f"WITH an AS ({all_nodes_sql}) SELECT TRY_CAST(al.unique_id AS {lt}), TRY_CAST(ar.unique_id AS {rt}), {ml_w}::DOUBLE, 1.0::DOUBLE "
                f'FROM "{ml_tbl}" m JOIN an al ON CAST(al.unique_id AS VARCHAR) = m.u JOIN an ar ON CAST(ar.unique_id AS VARCHAR) = m.v '
                f"WHERE TRY_CAST(al.unique_id AS {lt}) IS NOT NULL AND TRY_CAST(ar.unique_id AS {rt}) IS NOT NULL AND CAST(al.unique_id AS VARCHAR) != CAST(ar.unique_id AS VARCHAR)"
            )
    finally:
        with contextlib.suppress(Exception):
            raw_con.unregister(del_tbl)
        if ml_pairs and all_nodes_sql:
            with contextlib.suppress(Exception):
                raw_con.unregister(ml_tbl)
