"""Active-learning clerical retraining, holdout quarantine, and 4-band holdout benchmarking."""

from __future__ import annotations

import contextlib
import copy
import logging
import math
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy import func, select, text

import fused_engine.splink_layer.training as _st
from fused_engine import blocking as bc
from fused_engine import sqlutil as su
from fused_engine.errors import FuseProblemError
from fused_engine.predict import compute_blocking_hash, scored_files_cover_cutpoint, write_pool_link_type
from fused_engine.splink_layer._compat import linker_link_type
from fused_engine.splink_layer.predict import create_splink_linker
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import (
    Label,
    LabelSet,
    Meta,
    ModelVersion,
    ReviewRound,
    _uuid7_str,
    canonical_model_version_id,
    resolve_model_version,
)

from .model_registry import (
    DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT,
    _as_dict,
    _clamp_settings_probabilities,
    _cleanup_linker_cursor,
    _done,
    _finish_job,
    _is_cancelled_error,
    _model_blocking_hash,
    _resolve_temp_dir,
    _ver_num,
    _version_dir_candidates,
    cleanup_linker_tables,
    is_finite_num,
    sanitize_float,
)
from .training_runner import _init_env, _raise_holdout_retrain_forbidden

if TYPE_CHECKING:
    from collections.abc import Iterable

    from sqlalchemy.orm import Session

    from fused_engine.schemas import JobContext
    from fused_engine.storage.store import ProjectStore

logger = logging.getLogger(__name__)


def _tr_pkg() -> Any:
    return sys.modules["fused_engine.training"]


def _strip_src_prefix(val: str) -> str:
    return su.canonical_source_name(val)


def known_token_sources(
    cfg: Mapping[str, Any] | None = None, input_tables: Mapping[str, str] | None = None, extra: Iterable[str] = ()
) -> set[str]:
    names: set[str] = {"default"}
    src_vals = [
        str(s[k])
        for s in ((cfg or {}).get("sources") or ())
        if isinstance(s, Mapping)
        for k in ("name", "alias", "table")
        if s.get(k)
    ]
    tbl_vals = [*(input_tables.keys() if input_tables else ()), *(input_tables.values() if input_tables else ())]
    for raw in (*src_vals, *tbl_vals, *extra):
        if s := str(raw).strip():
            cs = su.canonical_source_name(s)
            names.update((s, cs, f"src_{cs}", f"norm_{cs}", f"norm_src_{cs}"))
    return names


def _match_source_prefixed_token(raw_tok: str, srcs: list[str]) -> tuple[str, str, str, str] | None:
    tok_low = raw_tok.lower()
    for sl in srcs:
        if not tok_low.startswith(f"{sl.lower()}:"):
            continue
        actual_sl, rest, rest_low = raw_tok[: len(sl)], raw_tok[len(sl) + 1 :], tok_low[len(sl) + 1 :]
        for sr in srcs:
            needle = f":{sr.lower()}:"
            start = 0
            while (pos := rest_low.find(needle, start)) != -1:
                ul, ur = rest[:pos], rest[pos + len(needle) :]
                if ul and ur:
                    return (actual_sl, ul, rest[pos + 1 : pos + 1 + len(sr)], ur)
                start = pos + 1
    return None


def _fallback_colon_token(p_col: list[str], default_src: str) -> tuple[str, str, str, str] | None:
    if len(p_col) > 4 and p_col[0] and p_col[0] in p_col[2:]:
        k = p_col.index(p_col[0], 2)
        u_l, u_r = ":".join(p_col[1:k]), ":".join(p_col[k + 1 :])
        return (p_col[0], u_l, p_col[k], u_r) if u_l and u_r else None
    if len(p_col) == 4 and p_col[1] and p_col[3]:
        return (p_col[0] or default_src, p_col[1], p_col[2] or default_src, p_col[3])
    if len(p_col) == 2 and p_col[0] and p_col[1]:
        return (default_src, p_col[0], default_src, p_col[1])
    return None


def _split_side_token(part: str, default_src: str, srcs: list[str]) -> tuple[str, str]:
    low = part.lower()
    for s in srcs:
        if low.startswith(f"{s.lower()}:") and (rest := part[len(s) + 1 :]):
            return part[: len(s)], rest
    return default_src, part


def parse_review_pair_token(
    raw_tok: str, default_src: str = "default", known_sources: Iterable[str] | None = None
) -> tuple[str, str, str, str] | None:
    eff_srcs = known_token_sources(extra=(default_src, *(known_sources or ())))
    sorted_srcs = sorted((s for s in eff_srcs if s), key=len, reverse=True)
    if ":::" in raw_tok:
        p = raw_tok.split(":::", 3)
        if len(p) == 4 and p[1] and p[3]:
            return (p[0] or default_src, p[1], p[2] or default_src, p[3])
        if len(p) == 2 and p[0] and p[1]:
            sl, ul = _split_side_token(p[0], default_src, sorted_srcs)
            sr, ur = _split_side_token(p[1], default_src, sorted_srcs)
            return (sl, ul, sr, ur)
        return None
    if hit := _match_source_prefixed_token(raw_tok, sorted_srcs):
        return hit
    p_col = raw_tok.split(":")
    if len(p_col) in (2, 3) and p_col[0].lower() in {s.lower() for s in eff_srcs}:
        return None
    return _fallback_colon_token(p_col, default_src)


def _raise_empty_label_set(lsid: str) -> None:
    raise FuseProblemError(
        422,
        f"Label set '{lsid}' contains 0 labels; cannot retrain.",
        title="Empty Label Set",
        code="EMPTY_LABEL_SET",
        remediation="Provide at least one labeled pair before retraining the model.",
        context={"label_set_id": lsid},
    )


def _latest_round_out_model(session: Session, lsid: str) -> ModelVersion | None:
    q = (
        select(ReviewRound.model_out_version)
        .where(
            ReviewRound.label_set_id == lsid,
            ReviewRound.status != "aborted",
            ReviewRound.model_out_version.is_not(None),
        )
        .order_by(ReviewRound.finished_at.desc(), ReviewRound.started_at.desc(), ReviewRound.id.desc())
    )
    pkg = _tr_pkg()
    for out_ver in session.scalars(q):
        if (mv := cast("ModelVersion | None", pkg._get_model_version(session, out_ver))) is not None:
            return mv
    return None


def _resolve_retrain_parent(session: Session, lsid: str, round_id: str | None) -> ModelVersion | None:
    pkg = _tr_pkg()
    if round_id and (rr := session.get(ReviewRound, round_id)) is not None:
        if isinstance(rr.metrics_delta_json, dict) and rr.metrics_delta_json.get("kind") == "holdout_4band":
            _raise_holdout_retrain_forbidden()
        if (in_mv := cast("ModelVersion | None", pkg._get_model_version(session, rr.model_in_version))) is not None:
            return in_mv
    fallback = resolve_model_version(session, None, fallback_active=True)
    round_mv = _latest_round_out_model(session, lsid)
    if round_mv is not None and (
        fallback is None
        or (round_mv.created_at, _ver_num(round_mv.version)) > (fallback.created_at, _ver_num(fallback.version))
    ):
        return round_mv
    return fallback


def _find_em_root(session: Session, parent_ver: str | None) -> ModelVersion | None:
    if not parent_ver:
        return None
    pkg = _tr_pkg()
    cur: ModelVersion | None = pkg._get_model_version(session, parent_ver)
    seen: set[str] = set()
    while cur is not None and cur.kind == "labels":
        if cur.version in seen or not cur.parent_version:
            return None
        seen.add(cur.version)
        cur = pkg._get_model_version(session, cur.parent_version)
    return cur


def _resolve_retrain_prior(store: ProjectStore, parent_ver: str | None) -> tuple[dict[str, Any] | None, float]:
    if not parent_ver:
        return None, DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT
    with store.get_sqlite_session() as session:
        cur = _find_em_root(session, parent_ver)
        if cur is None:
            return None, DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT
        raw_tw: float | None = cur.threshold_weight
        thr = float(raw_tw) if raw_tw is not None else DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT
        return (dict(cur.settings_json) if cur.settings_json else None), thr


def _orient_label_pair(ul_v: str, sl_v: str, ur_v: str, sr_v: str) -> tuple[str, str, str, str]:
    if (sl_v, str(ul_v)) <= (sr_v, str(ur_v)):
        return ul_v, sl_v, ur_v, sr_v
    return ur_v, sr_v, ul_v, sl_v


def _strip_quarantine_side(
    raw_s: Any, raw_u: Any, only_src: str | None = None, known_sources: Iterable[str] | None = None
) -> tuple[str, str]:
    rs = str(raw_s or "").strip()
    cs = su.canonical_source_name(rs, lower=True) or "default"
    if only_src and cs == "default":
        cs = only_src
    u = str(raw_u if raw_u is not None else "")
    if ":" not in u:
        return cs, u
    pfx, rest = u.split(":", 1)
    if not rest:
        return cs, u
    p_can = su.canonical_source_name(pfx, lower=True)
    if pfx.lower() == "default" or (cs != "default" and p_can == cs):
        return cs, rest
    if cs == "default" and known_sources:
        k_can = {
            su.canonical_source_name(k, lower=True)
            for k in known_sources
            if su.canonical_source_name(k, lower=True) not in ("", "default")
        }
        if p_can in k_can:
            return p_can, rest
    return cs, u


def _canon_quarantine_pair(
    sl: Any, ul: Any, sr: Any, ur: Any, only_src: str | None = None, known_sources: Iterable[str] | None = None
) -> tuple[str, str, str, str]:
    c_sl, clean_ul = _strip_quarantine_side(sl, ul, only_src, known_sources)
    c_sr, clean_ur = _strip_quarantine_side(sr, ur, only_src, known_sources)
    ul_v, sl_v, ur_v, sr_v = _orient_label_pair(clean_ul, c_sl, clean_ur, c_sr)
    return (sl_v, ul_v, sr_v, ur_v)


def _extract_holdout_round_raw_pairs(session: Session, tok_srcs: set[str]) -> list[tuple[str, str, str, str]]:
    ho_ls_ids = set(session.scalars(select(LabelSet.id).where(LabelSet.kind == "holdout")).all())
    raw_pairs: list[tuple[str, str, str, str]] = []
    for rr in session.scalars(select(ReviewRound).where(ReviewRound.status != "aborted")).all():
        md = rr.metrics_delta_json if isinstance(rr.metrics_delta_json, Mapping) else {}
        if rr.label_set_id not in ho_ls_ids and md.get("kind") != "holdout_4band":
            continue
        pb = md.get("pair_band")
        tokens = [*(rr.record_ids_json or ()), *(pb.keys() if isinstance(pb, Mapping) else ())]
        for tok in tokens:
            if parsed := parse_review_pair_token(str(tok), "default", tok_srcs):
                raw_pairs.append(parsed)
    return raw_pairs


def _session_cfg_sources(session: Session) -> set[str]:
    m = session.get(Meta, 1)
    return known_token_sources(
        m.draft_config_json if m is not None and isinstance(m.draft_config_json, Mapping) else None
    )


def _collect_holdout_quarantine_pairs(
    session: Session, cand_rows: Sequence[Mapping[str, Any]], cfg_srcs: set[str] | None = None
) -> tuple[set[tuple[str, str, str, str]], str | None]:
    eff_cfg = cfg_srcs if cfg_srcs is not None else _session_cfg_sources(session)
    ho_lbls = session.execute(
        text(
            "SELECT lc.source_dataset_l, lc.unique_id_l, lc.source_dataset_r, lc.unique_id_r FROM labels_current lc JOIN label_sets ls ON ls.id = lc.label_set_id WHERE ls.kind = 'holdout'"
        )
    ).all()
    tok_srcs: set[str] = {"default"}
    for r in cand_rows:
        tok_srcs.update((str(r["source_dataset_l"] or "default"), str(r["source_dataset_r"] or "default")))
    raw_pairs: list[tuple[str, str, str, str]] = []
    for sl, ul, sr, ur in ho_lbls:
        s_a, s_b = str(sl or "default"), str(sr or "default")
        tok_srcs.update((s_a, s_b))
        raw_pairs.append((s_a, str(ul), s_b, str(ur)))
    raw_pairs.extend(_extract_holdout_round_raw_pairs(session, tok_srcs | eff_cfg))
    if not raw_pairs:
        return set(), None
    all_srcs = {*tok_srcs, *eff_cfg, *(p[0] for p in raw_pairs), *(p[2] for p in raw_pairs)}
    non_def = {c for s in all_srcs if (c := su.canonical_source_name(s, lower=True)) not in ("", "default")}
    only_src = next(iter(non_def)) if len(non_def) == 1 else None
    return {_canon_quarantine_pair(sl, ul, sr, ur, only_src, all_srcs) for sl, ul, sr, ur in raw_pairs}, only_src


def _query_retrain_label_rows(session: Session, lsid: str) -> list[dict[str, Any]]:
    q_lbl = text(
        "SELECT unique_id_l, source_dataset_l, unique_id_r, source_dataset_r, clerical_match_score, queue_source FROM ("
        "SELECT lc.unique_id_l, lc.source_dataset_l, lc.unique_id_r, lc.source_dataset_r, lc.clerical_match_score, lc.queue_source, "
        "CASE WHEN lc.label_set_id = :lsid THEN 0 ELSE 1 END AS __prio, lc.created_at AS __created_at, lc.id AS __id, "
        "ROW_NUMBER() OVER (PARTITION BY lc.source_dataset_l, CAST(lc.unique_id_l AS TEXT), lc.source_dataset_r, CAST(lc.unique_id_r AS TEXT) "
        "ORDER BY CASE WHEN lc.label_set_id = :lsid THEN 0 ELSE 1 END ASC, lc.created_at DESC, lc.id DESC) AS __rn "
        "FROM labels_current lc JOIN label_sets ls ON ls.id = lc.label_set_id WHERE (lc.label_set_id = :lsid OR ls.kind = 'imported') AND ls.kind != 'holdout') "
        "WHERE __rn = 1 ORDER BY __prio ASC, __created_at DESC, __id DESC"
    )
    rows = session.execute(q_lbl, {"lsid": lsid}).all()
    pylist = [
        {
            "unique_id_l": str(r[0]),
            "source_dataset_l": str(r[1] or "default"),
            "unique_id_r": str(r[2]),
            "source_dataset_r": str(r[3] or "default"),
            "clerical_match_score": None if r[4] is None else float(r[4]),
            "queue_source": None if r[5] is None else str(r[5]),
        }
        for r in rows
    ]
    cfg_srcs = _session_cfg_sources(session)
    quarantined, only_src = _collect_holdout_quarantine_pairs(session, pylist, cfg_srcs)
    if quarantined:
        known_srcs = (
            {str(r["source_dataset_l"]) for r in pylist}
            | {str(r["source_dataset_r"]) for r in pylist}
            | cfg_srcs
            | {q[0] for q in quarantined}
            | {q[2] for q in quarantined}
        )
        pylist = [
            r
            for r in pylist
            if _canon_quarantine_pair(
                r["source_dataset_l"], r["unique_id_l"], r["source_dataset_r"], r["unique_id_r"], only_src, known_srcs
            )
            not in quarantined
        ]
    if not any(r["clerical_match_score"] is not None for r in pylist):
        _raise_empty_label_set(lsid)
    return pylist


def _load_retrain_state(
    store: ProjectStore, lsid: str, round_id: str | None = None
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, str | None, float]:
    with store.get_sqlite_session() as session:
        ls = session.get(LabelSet, lsid)
        if ls is None:
            raise FuseProblemError(
                404,
                f"Label set '{lsid}' not found.",
                title="Label Set Not Found",
                code="LABEL_SET_NOT_FOUND",
                remediation="Ensure the label_set_id exists in the active project.",
                context={"label_set_id": lsid},
            )
        if ls.kind == "holdout":
            _raise_holdout_retrain_forbidden()
        if not (
            session.scalar(
                select(func.count(Label.id)).where(Label.label_set_id == lsid, Label.clerical_match_score.is_not(None))
            )
            or 0
        ):
            _raise_empty_label_set(lsid)
        pylist = _tr_pkg()._query_retrain_label_rows(session, lsid)
        mv = _resolve_retrain_parent(session, lsid, round_id)
        parent_settings = dict(mv.settings_json) if mv and mv.settings_json else None
        parent_ver = mv.version if mv else None
        parent_thr = (
            float(mv.threshold_weight)
            if mv and mv.threshold_weight is not None
            else DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT
        )
        return pylist, parent_settings, parent_ver, parent_thr


def _source_alias_variants(*names: str) -> list[str]:
    out: list[str] = []
    for nm in names:
        if not nm:
            continue
        cn = su.canonical_source_name(nm)
        out.extend((nm, cn))
        if cn:
            out.extend((f"src_{cn}", f"norm_{cn}", f"norm_src_{cn}"))
    return list(dict.fromkeys(x for x in out if x))


def _bind_cfg_source_aliases(cfg: Mapping[str, Any], src_map: dict[str, str], src_map_lower: dict[str, str]) -> None:
    for s in cfg.get("sources") or ():
        if not isinstance(s, Mapping):
            continue
        raw_names = [v.strip() for fld in ("name", "alias", "table") if isinstance(v := s.get(fld), str) and v.strip()]
        matched_k = next(
            (
                hit
                for rn in raw_names
                for c in (rn, su.canonical_source_name(rn))
                if (hit := src_map.get(c) or src_map_lower.get(c.lower())) is not None
            ),
            None,
        )
        if matched_k is not None:
            for alias in _source_alias_variants(*raw_names):
                src_map.setdefault(alias, matched_k)
                src_map_lower.setdefault(alias.lower(), matched_k)


def _populate_label_source_maps(
    input_tables: dict[str, str], cfg: dict[str, Any]
) -> tuple[dict[str, str], dict[str, str]]:
    src_map, src_map_lower = dict[str, str](), dict[str, str]()
    for k, tbl in input_tables.items():
        for alias in _source_alias_variants(k, tbl):
            src_map[alias] = k
            src_map_lower.setdefault(alias.lower(), k)
    _bind_cfg_source_aliases(cfg, src_map, src_map_lower)
    if len(input_tables) == 1:
        only_k = next(iter(input_tables))
        for d in (src_map, src_map_lower):
            d.setdefault("default", only_k)
            d.setdefault("", only_k)
    return src_map, src_map_lower


def _query_native_colon_uids(con: Any, target_tbl: str, col_name: str, colon_cands: list[str]) -> set[str]:
    if not colon_cands:
        return set()
    q_col = su.escape_identifier(col_name)
    rows = con.execute(
        f"SELECT DISTINCT CAST({q_col} AS VARCHAR) FROM {su.escape_identifier(target_tbl)} WHERE CAST({q_col} AS VARCHAR) IN (SELECT UNNEST(?::VARCHAR[]))",  # noqa: S608
        [colon_cands],
    ).fetchall()
    return {str(r[0]) for r in rows if r[0] is not None}


def _is_calibrated_threshold(mv: ModelVersion | None) -> bool:
    if mv is None or mv.threshold_weight is None:
        return False
    if abs(float(mv.threshold_weight) - DEFAULT_UNCALIBRATED_THRESHOLD_WEIGHT) > 1e-9:
        return True
    return (
        mv.kind == "labels"
        or int(mv.label_count or 0) > 0
        or bool((mv.settings_json or {}).get("__fuse_threshold_calibrated"))
    )


def _resolve_parent_threshold_anchor(store: ProjectStore, parent_ver: str | None) -> float | None:
    if not parent_ver:
        return None
    with store.get_sqlite_session() as session:
        root = _find_em_root(session, parent_ver)
        return float(root.threshold_weight) if _is_calibrated_threshold(root) and root is not None else None


def _probe_source_uid_meta(
    con: Any,
    k: str,
    tbl: str,
    uid_low: str,
    cfg_src_uids: set[str],
    eff_cfg: Mapping[str, Any],
    aligned_tables: Mapping[str, str] | None,
    colon_cands: list[str],
) -> tuple[str, set[str]]:
    target_tbl = str((aligned_tables or {}).get(k) or tbl)
    desc = con.execute(f"DESCRIBE {su.escape_identifier(target_tbl)}").fetchall()
    col_types = {str(r[0]).lower(): str(r[1]).upper() for r in desc}
    col_names = {str(r[0]).lower(): str(r[0]) for r in desc}
    use_uid = uid_low in col_types and (
        (aligned_tables is not None and k in aligned_tables) or uid_low not in cfg_src_uids
    )
    active_uid = uid_low if use_uid else su.resolve_unique_id_col(con, str(tbl), cfg=eff_cfg, source_name=k).lower()
    uid_type = col_types.get(active_uid, "")
    q_tbl = target_tbl if active_uid in col_names else str(tbl)
    q_col = col_names.get(active_uid, active_uid)
    return uid_type, _query_native_colon_uids(con, q_tbl, q_col, colon_cands)


def _dedup_canonical_label_rows(pylist: Sequence[Mapping[str, Any]], norm_side: Any) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, str, str]] = set()
    decided: list[dict[str, Any]] = []
    for r in pylist:
        ul_raw, sl_raw = norm_side(r.get("unique_id_l"), r.get("source_dataset_l"))
        ur_raw, sr_raw = norm_side(r.get("unique_id_r"), r.get("source_dataset_r"))
        ul_v, sl_v, ur_v, sr_v = _orient_label_pair(ul_raw, sl_raw, ur_raw, sr_raw)
        key = (sl_v, str(ul_v), sr_v, str(ur_v))
        if key in seen:
            continue
        seen.add(key)
        if (sc := r.get("clerical_match_score")) is not None:
            qs = r.get("queue_source")
            decided.append(
                {
                    "unique_id_l": ul_v,
                    "source_dataset_l": sl_v,
                    "unique_id_r": ur_v,
                    "source_dataset_r": sr_v,
                    "clerical_match_score": float(sc),
                    "queue_source": None if qs is None else str(qs),
                }
            )
    return decided


def _collect_colon_uid_candidates(pylist: Sequence[Mapping[str, Any]]) -> list[str]:
    found: set[str] = set()
    for r in pylist:
        for fld in ("unique_id_l", "unique_id_r"):
            u = str(r.get(fld) if r.get(fld) is not None else "")
            if ":" in u:
                found.add(u)
    return list(found)


def _normalize_label_side(
    raw_u: Any,
    raw_s: Any,
    src_map: Mapping[str, str],
    src_map_lower: Mapping[str, str],
    aliases_by_k: Mapping[str, Sequence[str]],
    native_colon_uids: Mapping[str, set[str]],
) -> tuple[str, str]:
    rs = (str(raw_s).strip() if raw_s is not None else "") or "default"
    crs = su.canonical_source_name(rs)
    ms = src_map.get(rs) or src_map_lower.get(rs.lower()) or src_map_lower.get(crs.lower(), crs)
    u = str(raw_u if raw_u is not None else "")
    if u in native_colon_uids.get(ms, ()):
        return u, ms
    u_low = u.lower()
    pfxs = dict.fromkeys(
        (rs, crs, ms, *((f"src_{ms}", f"norm_{ms}", f"norm_src_{ms}") if ms else ()), *aliases_by_k.get(ms, ()))
    )
    for pfx in pfxs:
        if pfx and u_low.startswith(f"{pfx.lower()}:"):
            return u.split(":", 1)[1], ms
    return u, ms


def _scan_sources_for_labels(
    con: Any,
    input_tables: Mapping[str, str],
    uid_low: str,
    cfg_src_uids: set[str],
    eff_cfg: Mapping[str, Any],
    aligned_tables: Mapping[str, str] | None,
    colon_cands: list[str],
) -> tuple[list[str], dict[str, set[str]]]:
    uid_types: list[str] = []
    native_colon_uids: dict[str, set[str]] = {}
    for k, tbl in input_tables.items():
        try:
            uid_type, src_colons = _probe_source_uid_meta(
                con, k, tbl, uid_low, cfg_src_uids, eff_cfg, aligned_tables, colon_cands
            )
            uid_types.append(uid_type)
            native_colon_uids[k] = src_colons
        except Exception as exc:
            if _is_cancelled_error(exc, con):
                raise
    return uid_types, native_colon_uids


def _register_labels_table(
    con: Any,
    input_tables: dict[str, str],
    cfg: dict[str, Any],
    active_settings: dict[str, Any] | None,
    lsid: str,
    pylist: list[dict[str, Any]],
    *,
    aligned_tables: Mapping[str, str] | None = None,
) -> str:
    cfg_uid = (active_settings or {}).get("unique_id_column_name") or cfg.get("unique_id_column_name")
    first_src, first_tbl = next(iter(input_tables.items())) if input_tables else ("", "")
    uid_col = str(
        cfg_uid
        or (
            su.resolve_unique_id_col(con, str(first_tbl), cfg=cfg, source_name=first_src)
            if input_tables
            else "unique_id"
        )
    )
    cfg_src_uids = {
        str(u).strip().lower()
        for s in (cfg.get("sources") or ())
        if isinstance(s, Mapping) and isinstance(u := s.get("unique_id_col"), str) and u.strip()
    }
    eff_cfg = cfg if cfg_src_uids else ({**cfg, "unique_id_column_name": cfg_uid} if cfg_uid else cfg)
    src_map, src_map_lower = _populate_label_source_maps(input_tables, cfg)
    aliases_by_k: dict[str, list[str]] = {}
    for al, target_k in src_map.items():
        aliases_by_k.setdefault(target_k, []).append(al)
    uid_types, native_colon_uids = _scan_sources_for_labels(
        con, input_tables, uid_col.lower(), cfg_src_uids, eff_cfg, aligned_tables, _collect_colon_uid_candidates(pylist)
    )
    norm_rows = _dedup_canonical_label_rows(
        pylist, lambda ru, rs: _normalize_label_side(ru, rs, src_map, src_map_lower, aliases_by_k, native_colon_uids)
    )
    slug = re.sub(r"[^a-zA-Z0-9_]", "_", lsid)
    labels_tbl = f"_labels_{slug}"
    raw_tbl = f"_arrow_labels_{slug}"
    schema = pa.schema(
        [
            ("unique_id_l", pa.string()),
            ("source_dataset_l", pa.string()),
            ("unique_id_r", pa.string()),
            ("source_dataset_r", pa.string()),
            ("clerical_match_score", pa.float64()),
            ("queue_source", pa.string()),
        ]
    )
    con.register(raw_tbl, pa.Table.from_pylist(norm_rows, schema=schema))
    try:
        int_sql_type = (
            _st.resolve_int_uid_sql_type(uid_types) if (input_tables and len(uid_types) == len(input_tables)) else None
        )
        ul = f"TRY_CAST(unique_id_l AS {int_sql_type})" if int_sql_type is not None else "unique_id_l"
        ur = f"TRY_CAST(unique_id_r AS {int_sql_type})" if int_sql_type is not None else "unique_id_r"
        q_ul = su.escape_identifier(f"{uid_col}_l")
        q_ur = su.escape_identifier(f"{uid_col}_r")
        con.execute(
            f"CREATE OR REPLACE TABLE {su.escape_identifier(labels_tbl)} AS SELECT {ul} AS {q_ul}, source_dataset_l, {ur} AS {q_ur}, source_dataset_r, clerical_match_score, queue_source FROM {su.escape_identifier(raw_tbl)}"  # noqa: S608
        )
    finally:
        with contextlib.suppress(Exception):
            con.unregister(raw_tbl)
    return labels_tbl


def _prev_pool_link_type(prev: Path, in_mv_lt: Any) -> tuple[str | None, bool]:
    sidecar = prev.with_suffix(".link_type")
    if sidecar.is_file():
        with contextlib.suppress(OSError):
            if lt_raw := sidecar.read_text(encoding="utf-8").strip().partition("|")[0].strip():
                return su.normalize_link_mode(lt_raw), True
    return (su.normalize_link_mode(in_mv_lt), False) if in_mv_lt else (None, False)


def _parquet_has_rows(path: Path) -> bool:
    if not (path.is_file() and su.is_valid_parquet(path)):
        return False
    with contextlib.suppress(Exception):
        return int(pq.read_metadata(path).num_rows) > 0
    return False


def _write_rescored_pool(
    con: Any, linker: Any, prev: Path, nxt: Path, round_id: str, lt: str | None, has_sidecar: bool, seed: int
) -> bool:
    try:
        _tr_pkg().score_pool_pairs(linker, prev, nxt, threshold_match_weight=None, overwrite=True)
        out_ok = nxt.is_file() and su.is_valid_parquet(nxt)
    except Exception as err:
        if _is_cancelled_error(err, con):
            raise
        logger.warning("Failed rescoring review pool %s -> %s for round %s: %s", prev, nxt, round_id, err)
        return False
    if out_ok and has_sidecar and lt is not None:
        write_pool_link_type(nxt, lt, seed=seed)
    return out_ok


def _rescore_round_pool(
    con: Any,
    linker: Any,
    prev: Path,
    nxt: Path,
    round_id: str,
    lt: str | None,
    has_sidecar: bool,
    thr_w: float,
    *,
    prev_thr: float | None = None,
    seed: int = 42,
) -> tuple[int | None, float | None]:
    pkg = _tr_pkg()
    if not pkg._write_rescored_pool(con, linker, prev, nxt, round_id, lt, has_sidecar, seed):
        return None, None
    if not (_parquet_has_rows(prev) and _parquet_has_rows(nxt)):
        return None, None
    try:
        flips, rate = pkg.compute_pool_flip_rate(con, prev, nxt, threshold_weight=thr_w, prev_threshold_weight=prev_thr)
        return flips, rate
    except Exception as err:
        if _is_cancelled_error(err, con):
            raise
        logger.warning("Failed computing pool flip rate for round %s: %s", round_id, err)
        return None, None


def _load_round_in_meta(store: ProjectStore, round_id: str) -> tuple[str | None, str, Any, float | None] | None:
    with store.get_sqlite_session() as session:
        if (r_obj := session.get(ReviewRound, round_id)) is None:
            return None
        in_ver = r_obj.model_in_version
        in_mv = _tr_pkg()._get_model_version(session, in_ver)
        in_bhash = (
            in_mv.blocking_hash if in_mv and in_mv.blocking_hash not in ("", "0000000000000000", "initial") else ""
        )
        in_mv_lt = (in_mv.settings_json or {}).get("link_type") if in_mv else None
        in_thr = float(in_mv.threshold_weight) if in_mv and in_mv.threshold_weight is not None else None
        return in_ver, in_bhash, in_mv_lt, in_thr


def _find_round_prev_pool(pool_dir: Path, in_ver: str) -> Path | None:
    cands = [
        pool_dir / name
        for v in _version_dir_candidates(in_ver)
        for name in (f"review_pool_{v}.parquet", f"{v}.parquet")
    ]
    return next((p for p in cands if p.is_file() and su.is_valid_parquet(p)), None)


def _rescore_round_if_eligible(
    con: Any,
    store: ProjectStore,
    linker: Any,
    round_id: str,
    in_meta: tuple[str | None, str, Any, float | None],
    version: str,
    thr_w: float,
    prev_thr: float | None,
    seed: int | None,
) -> tuple[int | None, float | None]:
    in_ver, in_bhash, in_mv_lt, in_thr = in_meta
    if store.in_memory or not store.pairs_dir.exists() or linker is None or not in_ver:
        return None, None
    cfg = store.read_config() if hasattr(store, "read_config") else {}
    bhash = str(cfg.get("active_blocking_hash") or in_bhash or "")
    if not bhash or (prev := _find_round_prev_pool(store.pairs_dir / bhash / "pool", in_ver)) is None:
        return None, None
    raw_lt = linker_link_type(linker)
    lt = su.normalize_link_mode(raw_lt) if raw_lt else None
    prev_lt, has_sidecar = _prev_pool_link_type(prev, in_mv_lt)
    if prev_lt is not None and lt is not None and prev_lt != lt:
        return None, None
    c_out = canonical_model_version_id(version)
    nxt = prev.parent / f"{'review_pool_' if prev.name.startswith('review_pool_') else ''}{c_out}.parquet"
    eff_prev_thr = prev_thr if prev_thr is not None else in_thr
    eff_seed = su.resolve_project_seed(cfg, seed)
    return _rescore_round_pool(
        con, linker, prev, nxt, round_id, lt, has_sidecar, thr_w, prev_thr=eff_prev_thr, seed=eff_seed
    )


def _persist_completed_round(
    store: ProjectStore,
    round_id: str,
    version: str,
    flips: int | None,
    flip_rate: float | None,
    *,
    pos_cnt: int | None = None,
    neg_cnt: int | None = None,
) -> None:
    @retriable_uow()
    def _write_round() -> None:
        cm = store.uow if hasattr(store, "uow") else store.get_sqlite_session
        with cm() as s:
            if (obj := s.get(ReviewRound, round_id)) is None:
                return
            obj.model_out_version = version
            obj.status = "completed"
            obj.finished_at = datetime.now(UTC)
            obj.pool_pair_flips = flips
            obj.pool_flip_rate = flip_rate
            if pos_cnt is not None or neg_cnt is not None:
                cur_md = dict(obj.metrics_delta_json) if isinstance(obj.metrics_delta_json, Mapping) else {}
                if pos_cnt is not None:
                    cur_md["positive_labels"] = int(pos_cnt)
                if neg_cnt is not None:
                    cur_md["negative_labels"] = int(neg_cnt)
                obj.metrics_delta_json = cur_md
            s.add(obj)

    _write_round()


def _update_round_on_retrain(
    con: Any,
    store: ProjectStore,
    linker: Any,
    round_id: str,
    version: str,
    thr_w: float,
    *,
    prev_thr: float | None = None,
    seed: int | None = None,
    pos_cnt: int | None = None,
    neg_cnt: int | None = None,
) -> None:
    if (in_meta := _load_round_in_meta(store, round_id)) is None:
        return
    flips, flip_rate = _rescore_round_if_eligible(con, store, linker, round_id, in_meta, version, thr_w, prev_thr, seed)
    _persist_completed_round(store, round_id, version, flips, flip_rate, pos_cnt=pos_cnt, neg_cnt=neg_cnt)


def _retrain_blocking_rules(
    con: Any, aligned_tables: Mapping[str, str], cfg: Mapping[str, Any], settings_dict: Mapping[str, Any]
) -> list[Any]:
    expanded = [b for r in (cfg.get("blocking") or []) for b in bc.expand_blocking_rule(r)]
    return bc.filter_rules_for_tables(con, list(aligned_tables.values()), expanded) or list(
        settings_dict.get("blocking_rules_to_generate_predictions") or []
    )


def _resolve_retrain_link_type(cfg: dict[str, Any], input_tables: dict[str, str], link_type: Any) -> Any:
    if len(input_tables) >= 2 and su.normalize_link_mode(link_type) in ("dedupe", "dedupe_only"):
        lt_src: dict[str, Any] = cfg
    else:
        lt_src = {"link_mode": link_type or cfg.get("link_mode", "dedupe_only")}
    return su.resolve_link_type(lt_src, len(input_tables))


def _strip_unfixed_m_probs(comparisons: Any) -> list[Any]:
    if not isinstance(comparisons, list):
        return []
    out: list[Any] = []
    for comp in copy.deepcopy(comparisons):
        if isinstance(comp, dict) and isinstance(lvs := comp.get("comparison_levels"), list):
            for lv in lvs:
                if isinstance(lv, dict) and not lv.get("fix_m_probability"):
                    lv.pop("m_probability", None)
        out.append(comp)
    return out


def _default_retrain_settings_dict(
    cfg: dict[str, Any],
    input_tables: dict[str, str],
    params: dict[str, Any],
    uid_col: str,
    fallback_settings: Mapping[str, Any] | None,
) -> dict[str, Any]:
    fb = fallback_settings or {}
    blocking_rules = [b for r in (cfg.get("blocking") or []) for b in bc.expand_blocking_rule(r)] or list(
        fb.get("blocking_rules_to_generate_predictions") or []
    )
    cmps = (
        copy.deepcopy(cfg.get("comparisons"))
        if cfg.get("comparisons")
        else _strip_unfixed_m_probs(params.get("comparisons") or fb.get("comparisons"))
    )
    return {
        "link_type": su.resolve_link_type(cfg, len(input_tables)),
        "unique_id_column_name": uid_col,
        "blocking_rules_to_generate_predictions": blocking_rules,
        "comparisons": cmps,
    }


def _build_retrain_settings(
    con: Any,
    cfg: dict[str, Any],
    input_tables: dict[str, str],
    params: dict[str, Any],
    saved: dict[str, Any],
    active_settings: dict[str, Any] | None,
    *,
    fallback_settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    first_src, first_tbl = next(iter(input_tables.items()))
    fb_uid = (fallback_settings or {}).get("unique_id_column_name")
    uid_col = str(
        params.get("unique_id_column_name")
        or fb_uid
        or cfg.get("unique_id_column_name")
        or su.resolve_unique_id_col(con, first_tbl, cfg=cfg, source_name=first_src)
    )
    if "settings_dict" in saved:
        settings_dict = dict(saved["settings_dict"])
    elif active_settings:
        settings_dict = copy.deepcopy(dict(active_settings))
    else:
        settings_dict = _default_retrain_settings_dict(cfg, input_tables, params, uid_col, fallback_settings)
    if not settings_dict.get("unique_id_column_name"):
        settings_dict["unique_id_column_name"] = uid_col
    settings_dict.pop("__fuse_splink_version", None)
    settings_dict["link_type"] = _resolve_retrain_link_type(cfg, input_tables, settings_dict.get("link_type"))
    if not settings_dict.get("comparisons"):
        raise ValueError("Comparisons are required for retrain_round job.")
    return settings_dict


def _rec_at_threshold(recs: Sequence[Mapping[str, Any]], thr_w: float) -> Mapping[str, Any]:
    above = [r for r in recs if sanitize_float(r.get("truth_threshold", thr_w)) >= thr_w - 1e-6]
    if above:
        return min(above, key=lambda r: sanitize_float(r.get("truth_threshold", thr_w)))
    p = sanitize_float(recs[0].get("p", 0.0)) if recs else 0.0
    n = sanitize_float(recs[0].get("n", 0.0)) if recs else 0.0
    return {
        "truth_threshold": thr_w,
        "f1": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f0_5": 0.0,
        "f2": 0.0,
        "phi": 0.0,
        "accuracy": n / (p + n) if (p + n) > 0.0 else 0.0,
    }


def _compute_parent_baseline_f1(
    con: Any,
    store: ProjectStore,
    aligned_tables: Mapping[str, str],
    cfg: dict[str, Any],
    input_tables: dict[str, str],
    params: dict[str, Any],
    linker: Any,
    labels_tbl: str,
    parent_settings: dict[str, Any] | None,
    prior_settings: dict[str, Any] | None,
    parent_thr: float,
) -> float | None:
    if not parent_settings or parent_settings == prior_settings:
        in_recs = _st.evaluate_thresholds_from_labels(
            linker, labels_table_name=labels_tbl, match_weight_round_to_nearest=0.1
        )
        return sanitize_float(_rec_at_threshold(in_recs, parent_thr).get("f1", 0.0)) if in_recs else None
    p_linker: Any = None
    try:
        p_sdict = _build_retrain_settings(con, cfg, input_tables, params, {}, parent_settings)
        p_linker = create_splink_linker(
            con=con,
            input_tables=aligned_tables,
            settings=p_sdict,
            temp_dir=_resolve_temp_dir(store),
            validate_settings=False,
        )
        with contextlib.suppress(Exception):
            _tr_pkg().materialize_tf_tables(
                con,
                p_linker,
                list(aligned_tables.values()),
                cache_dir=None if getattr(store, "in_memory", False) else store.cache_dir,
                force=False,
            )
        in_recs = _st.evaluate_thresholds_from_labels(
            p_linker, labels_table_name=labels_tbl, match_weight_round_to_nearest=0.1
        )
        return sanitize_float(_rec_at_threshold(in_recs, parent_thr).get("f1", 0.0)) if in_recs else None
    finally:
        cleanup_linker_tables(con, p_linker)


def _retrain_estimate_m_stage(
    ctx: JobContext,
    linker: Any,
    labels_tbl: str,
    lcnt: int,
    has_pos: bool,
    parent_ver: Any,
    prior_thr: float,
    saved: dict[str, Any],
    ckpt_file: Path,
    *,
    baseline_fn: Any = None,
) -> Any:
    pkg = _tr_pkg()
    if not pkg._begin(ctx, "estimate_m", 60, saved, "settings_dict"):
        return linker
    if "baseline_f1" not in saved:
        with contextlib.suppress(Exception):
            if baseline_fn is not None:
                if (bf1 := baseline_fn()) is not None:
                    saved["baseline_f1"] = bf1
            elif in_recs := _st.evaluate_thresholds_from_labels(
                linker, labels_table_name=labels_tbl, match_weight_round_to_nearest=0.1
            ):
                saved["baseline_f1"] = sanitize_float(_rec_at_threshold(in_recs, prior_thr).get("f1", 0.0))
    if has_pos:
        linker = pkg.estimate_m_from_pairwise_labels(linker, labels_table_name=labels_tbl) or linker
    saved.setdefault("parent_version", parent_ver)
    saved.setdefault("threshold_weight", round(prior_thr, 1))
    saved["settings_dict"] = _as_dict(linker)
    _done(ctx, "estimate_m", lcnt, ckpt=(ckpt_file, saved))
    return linker


def _clamp_shrunk_threshold(recs: Sequence[Mapping[str, Any]], raw_thr: float, candidate: float) -> float:
    pos_rows = [r for r in recs if sanitize_float(r.get("tp", 0.0)) > 0.0] or [
        r for r in recs if sanitize_float(r.get("f1", 0.0)) > 0.0
    ]
    max_pos = max((sanitize_float(r.get("truth_threshold", raw_thr)) for r in pos_rows), default=raw_thr)
    sep_rows = [r for r in recs if sanitize_float(r.get("tn", 0.0)) > 0.0]
    min_sep = (
        min(raw_thr, min(sanitize_float(r.get("truth_threshold", raw_thr)) for r in sep_rows))
        if sep_rows
        else min(raw_thr, max_pos)
    )
    hi = math.floor((max_pos + 1e-6) * 10.0) / 10.0
    lo = math.ceil((min_sep - 1e-6) * 10.0) / 10.0
    return max(lo, min(hi, candidate)) if lo <= hi else min(hi, round(raw_thr, 1))


def _select_retrain_threshold_metrics(
    recs: Sequence[Mapping[str, Any]],
    pos_cnt: int,
    neg_cnt: int,
    parent_thr: float,
    thr_w: float,
    saved: dict[str, Any],
    *,
    anchor_thr: float | None = None,
) -> tuple[dict[str, float], float]:
    best = max(
        recs,
        key=lambda r: (
            sanitize_float(r.get("f1", 0.0)),
            sanitize_float(r.get("accuracy", 0.0)),
            sanitize_float(r.get("truth_threshold", parent_thr)),
        ),
    )
    has_enough = pos_cnt >= 2 and neg_cnt >= 2
    if has_enough and sanitize_float(best.get("f1", 0.0)) > 0.0:
        raw_thr = sanitize_float(best.get("truth_threshold", parent_thr))
        if anchor_thr is not None:
            w_shr = min(1.0, (pos_cnt + neg_cnt) / 50.0)
            cand = round(anchor_thr + w_shr * (raw_thr - anchor_thr), 1)
        else:
            cand = round(raw_thr, 1)
        thr_w = _clamp_shrunk_threshold(recs, raw_thr, cand)
    chosen = _rec_at_threshold(recs, thr_w)
    raw_mcc = chosen.get("mcc") if chosen.get("mcc") is not None else chosen.get("phi", 0.0)
    metrics = {k: sanitize_float(chosen.get(k, 0.0)) for k in ("f1", "precision", "recall", "accuracy", "f0_5", "f2")}
    metrics["mcc"] = sanitize_float(raw_mcc)
    metrics["pr_auc"] = _st.compute_pr_auc([dict(r) for r in recs if r.get("truth_threshold") is not None])
    if is_finite_num(bf1 := saved.get("baseline_f1")):
        metrics["baseline_f1"] = sanitize_float(bf1)
    return metrics, thr_w


def _retrain_evaluate_thresholds_stage(
    ctx: JobContext,
    linker: Any,
    labels_tbl: str,
    lcnt: int,
    pos_cnt: int,
    neg_cnt: int,
    parent_thr: float,
    saved: dict[str, Any],
    ckpt_file: Path,
    *,
    anchor_thr: float | None = None,
) -> tuple[dict[str, float], float]:
    metrics: dict[str, float] = saved.get("metrics_dict", {"f1": 0.0, "precision": 0.0, "recall": 0.0})
    thr_w = round(float(saved.get("threshold_weight", parent_thr)), 1)
    if not _tr_pkg()._begin(ctx, "evaluate_thresholds", 85, saved, "thresholds_evaluated"):
        return metrics, thr_w
    recs = _st.evaluate_thresholds_from_labels(linker, labels_table_name=labels_tbl, match_weight_round_to_nearest=0.1)
    if recs:
        metrics, thr_w = _select_retrain_threshold_metrics(
            recs, pos_cnt, neg_cnt, parent_thr, thr_w, saved, anchor_thr=anchor_thr
        )
        saved.update(metrics_dict=metrics, threshold_weight=thr_w, thresholds_evaluated=True)
        _done(ctx, "evaluate_thresholds", lcnt, ckpt=(ckpt_file, saved))
    else:
        _done(ctx, "evaluate_thresholds", lcnt, ckpt=None)
    return metrics, thr_w


def _retrain_save_model_stage(
    ctx: JobContext,
    con: Any,
    store: ProjectStore,
    linker: Any,
    input_tables: dict[str, str],
    aligned_tables: dict[str, str],
    cfg: dict[str, Any],
    settings_dict: dict[str, Any],
    lsid: Any,
    lcnt: int,
    seed: int,
    parent_ver: Any,
    thr_w: float,
    metrics: dict[str, float],
    saved: dict[str, Any],
    ckpt_file: Path,
    *,
    applied: bool = False,
) -> None:
    pkg = _tr_pkg()
    if not pkg._begin(ctx, "save_model", 95, saved, "model_version"):
        return
    if not (out_ver := str(saved.get("model_version") or "")):
        linker = cast("Any", _st.clamp_linker_probabilities(linker)) or linker
        meta = {
            "kind": "labels",
            "parent_version": saved.get("parent_version", parent_ver),
            "blocking_hash": _model_blocking_hash(
                con,
                input_tables,
                _retrain_blocking_rules(con, aligned_tables, cfg, settings_dict),
                link_type=su.reconcile_link_type(settings_dict, cfg, len(input_tables)),
                metablocking=cfg.get("metablocking"),
            ),
            "label_set_id": lsid,
            "label_count": lcnt,
            "threshold_weight": thr_w,
            "applied": applied,
            "description": f"Retrained model with label set {lsid} (seed={seed})",
            "seed": seed,
            "metrics": metrics,
        }
        mv = pkg.save_model_version(None, store, _clamp_settings_probabilities(_as_dict(linker)), meta)
        out_ver = mv.version
        saved.update(model_version=out_ver, threshold_weight=thr_w)
    _done(ctx, "save_model", lcnt, ckpt=(ckpt_file, saved))


def _count_registered_labels(con: Any, labels_tbl: str, lsid: str) -> tuple[int, int, int]:
    row = con.execute(
        f"SELECT COUNT(*) FILTER (WHERE clerical_match_score = 1.0), COUNT(*) FILTER (WHERE clerical_match_score = 0.0), COUNT(*) FROM {su.escape_identifier(labels_tbl)}"  # noqa: S608
    ).fetchone() or (0, 0, 0)
    pos_cnt = int(row[0] or 0)
    neg_cnt = int(row[1] or 0)
    decided_cnt = int(row[2] or 0)
    if pos_cnt + neg_cnt == 0:
        _raise_empty_label_set(lsid)
    return pos_cnt, neg_cnt, decided_cnt


def run_retrain_round_job(ctx: JobContext) -> None:
    pkg = _tr_pkg()
    ctx.check_cancelled()
    store = ctx.store
    params = dict(getattr(ctx, "params", {}) or {})
    if not (lsid := params.get("label_set_id")):
        raise ValueError("label_set_id is required for retrain_round job.")
    rid = str(params["round_id"]) if params.get("round_id") is not None else None
    pylist, parent_settings, parent_ver, parent_thr = pkg._load_retrain_state(store, str(lsid), round_id=rid)
    prior_settings, prior_thr = _resolve_retrain_prior(store, parent_ver)
    eff_prior_thr = prior_thr if prior_settings is not None else parent_thr
    anchor_thr = _resolve_parent_threshold_anchor(store, parent_ver)
    con: Any = None
    linker: Any = None
    labels_tbl: str | None = None
    temp_views: list[str] = []
    try:
        con, cfg, seed, input_tables, ckpt_file, saved = _init_env(ctx, params, "retrain_ckpt", "retrain_round job")
        settings_dict = _build_retrain_settings(
            con, cfg, input_tables, params, saved, prior_settings, fallback_settings=parent_settings
        )
        aligned_tables = pkg.prepare_widened_multisource_views(
            con, input_tables, temp_views, cfg=cfg, uid_col=settings_dict.get("unique_id_column_name")
        )
        labels_tbl = _register_labels_table(
            con, input_tables, cfg, settings_dict, str(lsid), pylist, aligned_tables=aligned_tables
        )
        pos_cnt, neg_cnt, lcnt = _count_registered_labels(con, labels_tbl, str(lsid))
        linker = create_splink_linker(
            con=con,
            input_tables=aligned_tables,
            settings=settings_dict,
            temp_dir=_resolve_temp_dir(store),
            validate_settings=False,
        )
        with contextlib.suppress(Exception):
            pkg.materialize_tf_tables(
                con,
                linker,
                list(aligned_tables.values()),
                cache_dir=None if getattr(store, "in_memory", False) else store.cache_dir,
                force=False,
            )

        def _bf1() -> float | None:
            return _compute_parent_baseline_f1(
                con,
                store,
                aligned_tables,
                cfg,
                input_tables,
                params,
                linker,
                labels_tbl,
                parent_settings,
                prior_settings,
                parent_thr,
            )

        linker = (
            _retrain_estimate_m_stage(
                ctx,
                linker,
                labels_tbl,
                lcnt,
                pos_cnt > 0,
                parent_ver,
                eff_prior_thr,
                saved,
                ckpt_file,
                baseline_fn=_bf1,
            )
            or linker
        )
        metrics, thr_w = pkg._retrain_evaluate_thresholds_stage(
            ctx, linker, labels_tbl, lcnt, pos_cnt, neg_cnt, eff_prior_thr, saved, ckpt_file, anchor_thr=anchor_thr
        )
        applied = bool(params["applied"]) if "applied" in params else not bool(rid)
        _retrain_save_model_stage(
            ctx,
            con,
            store,
            linker,
            input_tables,
            aligned_tables,
            cfg,
            settings_dict,
            lsid,
            lcnt,
            seed,
            parent_ver,
            thr_w,
            metrics,
            saved,
            ckpt_file,
            applied=applied,
        )
        out_ver = str(saved.get("model_version") or "")
        if rid and out_ver and pkg._begin(ctx, "update_round", 98):
            linker = cast("Any", _st.clamp_linker_probabilities(linker)) or linker
            _update_round_on_retrain(
                con,
                store,
                linker,
                rid,
                out_ver,
                thr_w,
                prev_thr=parent_thr,
                seed=seed,
                pos_cnt=pos_cnt,
                neg_cnt=neg_cnt,
            )
            _done(ctx, "update_round", lcnt)
        _finish_job(ctx, store, backup=True, applied=applied)
        ckpt_file.unlink(missing_ok=True)
    finally:
        _cleanup_linker_cursor(con, linker, labels_tbl, temp_views=temp_views)


def _valid_parquets_in_dir(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(f.resolve() for f in directory.glob("*.parquet") if f.is_file() and su.is_valid_parquet(f))


def discover_holdout_pair_files(
    con: Any, store: ProjectStore, mv: ModelVersion | None, cfg: Mapping[str, Any]
) -> tuple[str, list[Path], list[Path]]:
    if mv is None:
        return "", [], []
    input_tables = su.resolve_input_tables(con, dict(cfg))
    raw_rules = cfg.get("blocking") or (mv.settings_json or {}).get("blocking_rules_to_generate_predictions") or []
    expanded = [b for r in raw_rules for b in bc.expand_blocking_rule(r)]
    rules = bc.filter_rules_for_tables(con, list(input_tables.values()), expanded) if input_tables else []
    eff_lt = su.reconcile_link_type(mv.settings_json, cfg, len(input_tables))
    bhash = (
        compute_blocking_hash(con, input_tables, rules, link_type=eff_lt, metablocking=cfg.get("metablocking"))
        if (input_tables and rules)
        else str(cfg.get("active_blocking_hash") or mv.blocking_hash or "")
    )
    if not bhash or bhash in ("initial", "0000000000000000"):
        return "", [], []
    base_dir = (
        store.project_dir if not getattr(store, "in_memory", False) else getattr(store, "_in_memory_base_dir", None)
    )
    if base_dir is None:
        return bhash, [], []
    pbase = Path(base_dir) / "pairs" / bhash
    bfiles = _valid_parquets_in_dir(pbase / "blocked")
    sfiles = next(
        (vf for v in _version_dir_candidates(mv.version) if (vf := _valid_parquets_in_dir(pbase / "scored" / v))), []
    )
    return bhash, bfiles, sfiles


def _resolve_holdout_uid_and_source(
    cfg: Mapping[str, Any], input_tables: Mapping[str, str], mv: ModelVersion | None
) -> tuple[str | None, str]:
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping)]
    src_uids = [str(u).strip() for s in srcs if isinstance(u := s.get("unique_id_col"), str) and u.strip()]
    mv_uid = str((mv.settings_json or {}).get("unique_id_column_name") or "").strip() if mv else ""
    cfg_uid = str(cfg.get("unique_id_column_name") or "").strip()
    pref_uid = mv_uid or cfg_uid or (src_uids[0] if len(set(src_uids)) == 1 and src_uids else None)
    single_src = su.resolve_link_type(dict(cfg), max(1, len(input_tables) or len(srcs))) == "dedupe_only"
    if single_src:
        first_src = str(srcs[0].get("name") or "") if srcs else (next(iter(input_tables.keys()), "default"))
        return pref_uid, (first_src.strip() or "default")
    return pref_uid, "default"


def _add_seen_pair_with_mirror(
    out: set[tuple[str, str, str, str]], s_a: str, u_a: str, s_b: str, u_b: str, default_src: str
) -> None:
    out.add((s_a, u_a, s_b, u_b))
    if default_src != "default" and s_a == "default" and s_b == "default":
        out.add((default_src, u_a, default_src, u_b))
    elif default_src != "default" and s_a == default_src and s_b == default_src:
        out.add(("default", u_a, "default", u_b))


def _resolve_stripped_seen_side(raw_src: str, raw_uid: str, tok_srcs: set[str]) -> tuple[str, str]:
    c_src, strip_uid = _strip_quarantine_side(raw_src, raw_uid, None, tok_srcs)
    eff_src = (
        c_src if (c_src != "default" and raw_src.lower() == "default") else (su.canonical_source_name(raw_src) or c_src)
    )
    return eff_src, strip_uid


def _record_seen_pair(
    out: set[tuple[str, str, str, str]], sl: str, ul: str, sr: str, ur: str, default_src: str, tok_srcs: set[str]
) -> None:
    s_a, u_a = str(sl or "default"), str(ul)
    s_b, u_b = str(sr or "default"), str(ur)
    _add_seen_pair_with_mirror(out, s_a, u_a, s_b, u_b, default_src)
    eff_sa, strip_ua = _resolve_stripped_seen_side(s_a, u_a, tok_srcs)
    eff_sb, strip_ub = _resolve_stripped_seen_side(s_b, u_b, tok_srcs)
    if (eff_sa, strip_ua, eff_sb, strip_ub) != (s_a, u_a, s_b, u_b):
        _add_seen_pair_with_mirror(out, eff_sa, strip_ua, eff_sb, strip_ub, default_src)


def _collect_non_holdout_seen_pairs(
    store: ProjectStore, default_src: str, *, known_sources: Iterable[str] | None = None
) -> list[tuple[str, str, str, str]]:
    out: set[tuple[str, str, str, str]] = set()
    cfg = store.read_config() if hasattr(store, "read_config") else {}
    tok_srcs = known_token_sources(cfg, extra=(default_src, *(known_sources or ())))
    with store.get_sqlite_session() as s:
        non_ho = select(LabelSet.id).where(LabelSet.kind != "holdout")
        for sl, ul, sr, ur in s.execute(
            select(Label.src_l, Label.uid_l, Label.src_r, Label.uid_r).where(Label.label_set_id.in_(non_ho)).distinct()
        ).all():
            s_l_str, s_r_str = str(sl or "default"), str(sr or "default")
            tok_srcs.update((s_l_str, s_r_str))
            _record_seen_pair(out, s_l_str, str(ul), s_r_str, str(ur), default_src, tok_srcs)
        for (rids,) in s.execute(
            select(ReviewRound.record_ids_json).where(
                ReviewRound.label_set_id.in_(non_ho), ReviewRound.status != "aborted"
            )
        ).all():
            for tok in rids or ():
                if parsed := parse_review_pair_token(str(tok), default_src, tok_srcs):
                    _record_seen_pair(out, *parsed, default_src, tok_srcs)
    return sorted(out)


def _fallback_cfg_source_count(s: Mapping[str, Any], key: str, get_count: Any) -> int | None:
    rc = s.get("row_count")
    if is_finite_num(rc) and int(rc) >= 0:
        return int(rc)
    if not callable(get_count):
        return None
    for cand in (str(s.get("table") or ""), f"norm_{key}", f"src_{key}", key):
        if cand and (v := get_count(cand)) is not None and int(v) >= 0:
            return int(v)
    return None


def _compute_source_row_counts(
    con: Any, store: ProjectStore, cfg: Mapping[str, Any], input_tables: Mapping[str, str]
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for src_name, tbl_name in input_tables.items():
        if key := su.canonical_source_name(src_name, lower=True):
            with contextlib.suppress(Exception):
                counts[key] = int(su.count_table_rows(con, tbl_name, store))
    gc = getattr(store, "get_table_count", None)
    for s in cfg.get("sources") or ():
        if not isinstance(s, Mapping):
            continue
        key = su.canonical_source_name(str(s.get("name") or s.get("table") or "").strip(), lower=True)
        if key and key not in counts and (fb := _fallback_cfg_source_count(s, key, gc)) is not None:
            counts[key] = fb
    return counts


def persist_holdout_sample_round(
    con: Any,
    store: ProjectStore,
    *,
    label_set_id: str,
    model_version: str,
    blocked_src: Any,
    scored_src: Any,
    cutpoints: Sequence[float] = (-4.0, 0.0, 4.0),
    n_per_band: int = 250,
    seed: int = 42,
    blocking_hash: str = "",
) -> tuple[ReviewRound, dict[str, Any]]:
    pkg = _tr_pkg()
    cfg = store.read_config()
    input_tables = su.resolve_input_tables(con, cfg)
    mv = store.get_active_or_latest_model(model_version)
    pref_uid, default_src = _resolve_holdout_uid_and_source(cfg, input_tables, mv)
    eff_bhash = blocking_hash or pkg.discover_holdout_pair_files(con, store, mv, cfg)[0]
    source_row_counts = _compute_source_row_counts(con, store, cfg, input_tables)
    seen_pairs = _collect_non_holdout_seen_pairs(
        store, default_src, known_sources=known_token_sources(cfg, input_tables, (default_src,))
    )
    res: dict[str, Any] = pkg.sample_holdout_bands(
        con,
        blocked_src,
        scored_src,
        cutpoints=cutpoints,
        n_per_band=n_per_band,
        seed=seed,
        seen_pairs=seen_pairs or None,
        preferred_uid=pref_uid,
        default_source=default_src,
    )
    if not res["record_ids"]:
        raise FuseProblemError(
            422,
            "No blocked candidate pairs available to build holdout measuring sample.",
            title="Empty Holdout Pool",
            code="EMPTY_HOLDOUT_POOL",
            remediation="Relax blocking rules so candidate pairs are generated before sampling.",
        )
    rr_id = _uuid7_str()
    if not getattr(store, "in_memory", False):
        pkg.materialize_holdout_candidates(
            con,
            res["pairs"],
            store.project_dir / "review" / f"round_{rr_id}_candidates.parquet",
            preferred_uid=pref_uid,
        )
    metrics_delta = {
        "kind": "holdout_4band",
        "cutpoints": res["cutpoints"],
        "n_per_band": int(n_per_band),
        "seed": int(seed),
        "blocking_hash": eff_bhash,
        "source_row_counts": source_row_counts,
        "N_h": res["N_h"],
        "n_sampled": res["n_sampled"],
        "pair_band": res["pair_band"],
    }

    @retriable_uow()
    def _save() -> ReviewRound:
        cm = store.uow if hasattr(store, "uow") else store.get_sqlite_session
        with cm() as s:
            ho_ls_ids = list(s.scalars(select(LabelSet.id).where(LabelSet.kind == "holdout")))
            if ho_ls_ids:
                for stale_rr in s.scalars(
                    select(ReviewRound).where(
                        ReviewRound.label_set_id.in_(ho_ls_ids), ReviewRound.status == "in_progress"
                    )
                ):
                    stale_rr.status = "aborted"
                    s.add(stale_rr)
            rr = ReviewRound(
                id=rr_id,
                label_set_id=label_set_id,
                model_in_version=model_version,
                status="in_progress",
                record_ids_json=res["record_ids"],
                metrics_delta_json=metrics_delta,
                started_at=datetime.now(UTC),
            )
            s.add(rr)
            return rr

    return _save(), res


def _child_job_ctx(ctx: JobContext, sub_kind: str, sub_params: dict[str, Any]) -> JobContext:
    cls = type(ctx)
    return cls(
        job_id=ctx.job_id,
        kind=sub_kind,
        params=sub_params,
        store=ctx.store,
        cancel_flag=ctx.cancel_flag,
        _active_cursors=ctx._active_cursors,
        _cursor_lock=ctx._cursor_lock,
    )


def run_holdout_benchmark_job(ctx: JobContext) -> None:
    pkg = _tr_pkg()
    ctx.check_cancelled()
    store, params = ctx.store, dict(getattr(ctx, "params", {}) or {})
    ls_id = str(params["label_set_id"])
    req_mv = str(params["model_version"]) if params.get("model_version") else None
    cuts = [float(x) for x in (params.get("cutpoints") or (-4.0, 0.0, 4.0))]
    per_band = int(params.get("n_per_band") or 250)
    seed = su.resolve_project_seed(store.read_config(), params.get("seed"))
    if store.get_active_or_latest_model(req_mv) is None:
        pkg.run_training_job(_child_job_ctx(ctx, "train_em", {"kind": "em", "seed": seed}))
    mv = store.get_active_or_latest_model(req_mv)
    if mv is None:
        raise FuseProblemError(
            409,
            "No trained model available after EM training.",
            title="Model Missing",
            code="MODEL_NOT_FOUND",
            remediation="Train an EM model before generating a holdout sample.",
        )
    con = ctx.get_duckdb_cursor()
    try:
        _, bfiles, sfiles = pkg.discover_holdout_pair_files(con, store, mv, store.read_config())
    finally:
        with contextlib.suppress(Exception):
            con.close()
    if not bfiles or not sfiles or not scored_files_cover_cutpoint(sfiles, cuts[0]):
        pkg.run_predict_job(
            _child_job_ctx(
                ctx,
                "score_full",
                {"mode": "full", "model_version": mv.version, "score_floor": min(-4.0, cuts[0]), "seed": seed},
            )
        )
    con = ctx.get_duckdb_cursor()
    try:
        ctx.check_cancelled()
        bhash, bfiles, sfiles = pkg.discover_holdout_pair_files(con, store, mv, store.read_config())
        b_src: Any = bfiles or ("blocked_pairs" if su.table_exists(con, "blocked_pairs") else None)
        s_src: Any = sfiles or "scored_pairs"
        pkg.persist_holdout_sample_round(
            con,
            store,
            label_set_id=ls_id,
            model_version=mv.version,
            blocked_src=b_src,
            scored_src=s_src,
            cutpoints=cuts,
            n_per_band=per_band,
            seed=seed,
            blocking_hash=bhash,
        )
        ctx.report_progress(100, 100)
    finally:
        with contextlib.suppress(Exception):
            con.close()
