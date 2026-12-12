"""DuckDB pairwise label normalization, type alignment, and zero-copy Arrow registration."""

from __future__ import annotations

import contextlib
import re
from collections.abc import Mapping, Sequence
from typing import Any

import pyarrow as pa

import fused_engine.splink_layer.training as _st
from fused_engine import sqlutil as su
from fused_engine.splink_layer.em import CLERICAL_MATCH_THRESHOLD

from .label_tokens import _canon_quarantine_pair as _canon_quarantine_pair
from .label_tokens import _collect_holdout_quarantine_pairs as _collect_holdout_quarantine_pairs
from .label_tokens import _extract_holdout_round_raw_pairs as _extract_holdout_round_raw_pairs
from .label_tokens import _fallback_colon_token as _fallback_colon_token
from .label_tokens import _match_source_prefixed_token as _match_source_prefixed_token
from .label_tokens import _orient_label_pair as _orient_label_pair
from .label_tokens import _query_retrain_label_rows as _query_retrain_label_rows
from .label_tokens import _raise_empty_label_set as _raise_empty_label_set
from .label_tokens import _strip_quarantine_side as _strip_quarantine_side
from .label_tokens import _strip_src_prefix as _strip_src_prefix
from .label_tokens import known_token_sources as known_token_sources
from .label_tokens import parse_review_pair_token as parse_review_pair_token
from .model_registry import _is_cancelled_error, is_finite_num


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


def _is_unsure_score(sc: Any) -> bool:
    return sc is None or (is_finite_num(sc) and float(sc) == -1.0)


def _valid_decided_score(sc: Any) -> float | None:
    if not is_finite_num(sc):
        return None
    val = float(sc)
    return val if 0.0 <= val <= 1.0 else None


def _dedup_canonical_label_rows(pylist: Sequence[Mapping[str, Any]], norm_side: Any) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, str, str]] = set()
    active_unsure_overrides: set[tuple[str, str, str, str]] = set()
    decided: list[dict[str, Any]] = []
    for r in pylist:
        ul_raw, sl_raw = norm_side(r.get("unique_id_l"), r.get("source_dataset_l"))
        ur_raw, sr_raw = norm_side(r.get("unique_id_r"), r.get("source_dataset_r"))
        ul_v, sl_v, ur_v, sr_v = _orient_label_pair(ul_raw, sl_raw, ur_raw, sr_raw)
        key = (sl_v, str(ul_v), sr_v, str(ur_v))
        sc = r.get("clerical_match_score")
        prio = r.get("_prio")
        if _is_unsure_score(sc):
            if prio == 0 and key not in seen:
                active_unsure_overrides.add(key)
            continue
        if (val := _valid_decided_score(sc)) is None:
            continue
        if key in seen or (prio is not None and prio > 0 and key in active_unsure_overrides):
            continue
        seen.add(key)
        qs = r.get("queue_source")
        decided.append(
            {
                "unique_id_l": ul_v,
                "source_dataset_l": sl_v,
                "unique_id_r": ur_v,
                "source_dataset_r": sr_v,
                "clerical_match_score": val,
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


def _count_registered_labels(con: Any, labels_tbl: str, lsid: str) -> tuple[int, int, int]:
    score_expr = "TRY_CAST(clerical_match_score AS DOUBLE)"
    row = con.execute(
        f"SELECT COUNT(*) FILTER (WHERE isfinite({score_expr}) AND {score_expr} >= {CLERICAL_MATCH_THRESHOLD} AND {score_expr} <= 1.0), "  # noqa: S608
        f"COUNT(*) FILTER (WHERE isfinite({score_expr}) AND {score_expr} >= 0.0 AND {score_expr} < {CLERICAL_MATCH_THRESHOLD}) "
        f"FROM {su.escape_identifier(labels_tbl)}"
    ).fetchone() or (0, 0)
    pos_cnt = int(row[0] or 0)
    neg_cnt = int(row[1] or 0)
    decided_cnt = pos_cnt + neg_cnt
    if decided_cnt == 0:
        _raise_empty_label_set(lsid)
    return pos_cnt, neg_cnt, decided_cnt
