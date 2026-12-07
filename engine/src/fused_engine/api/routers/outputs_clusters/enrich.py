"""Cluster record enrichment helpers resolving normalized/raw source attributes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from fused_engine.api.deps import fetch_records_by_uids
from fused_engine.cluster.incremental import _configured_source_canon_map
from fused_engine.sqlutil import canonical_source_name, resolve_input_tables, resolve_link_type, table_exists

if TYPE_CHECKING:
    from fused_engine.api.deps import DuckCon
    from fused_engine.storage.store import ProjectStore


def _split_cluster_rec_uid(
    raw_u: str, raw_src: Any, *, is_multisource: bool, src_canon_map: Mapping[str, str]
) -> tuple[str, str]:
    canon_vals = {v.lower() for v in src_canon_map.values()}
    if raw_src is not None and (rs := str(raw_src).strip()):
        stripped = canonical_source_name(rs.lower())
        cs = src_canon_map.get(stripped, stripped)
        if ":" in raw_u:
            pfx, rest = raw_u.split(":", 1)
            p_strip = canonical_source_name(pfx.strip().lower())
            if src_canon_map.get(p_strip, p_strip).lower() == cs.lower():
                return cs, rest
        return cs, raw_u
    if is_multisource and ":" in raw_u:
        pfx, rest = raw_u.split(":", 1)
        canon_pfx = canonical_source_name(pfx.strip().lower())
        if not src_canon_map or canon_pfx in src_canon_map or canon_pfx in canon_vals:
            return src_canon_map.get(canon_pfx, canon_pfx), rest
    return "", raw_u


def _resolve_enrich_tables(con: DuckCon, eff_cfg: Mapping[str, Any], eff_srcs: Sequence[Any]) -> dict[str, str]:
    input_tables = resolve_input_tables(con, {**eff_cfg, "link_mode": "link_and_dedupe"})
    for s in eff_srcs:
        if not isinstance(s, Mapping) or not (sn := str(s.get("name") or "").strip()) or sn in input_tables:
            continue
        raw_t = str(s.get("table") or "").strip()
        cands = [c for c in (f"norm_{sn}", f"src_{sn}", raw_t, sn) if c]
        if hit := next((c for c in cands if table_exists(con, c)), None):
            input_tables[sn] = hit
            if raw_t and raw_t != sn and input_tables.get(raw_t) == hit:
                input_tables.pop(raw_t, None)
    return input_tables


def _merge_shadowed_enrich_records(
    con: DuckCon,
    input_tables: Mapping[str, str],
    lookup_uids: list[str],
    eff_cfg: Mapping[str, Any],
    by_key: dict[tuple[str, str], dict[str, Any]],
    by_uid: dict[str, dict[str, Any]],
) -> None:
    shadowed = {
        sk: f"src_{sk}" for sk, sv in input_tables.items() if sv.startswith("norm_") and table_exists(con, f"src_{sk}")
    }
    if not shadowed:
        return
    sb_key, sb_uid, _ = fetch_records_by_uids(con, shadowed, lookup_uids, skip_internal_cols=True, cfg=eff_cfg)
    for sk_pair, sv_row in sb_key.items():
        by_key.setdefault(sk_pair, sv_row)
    for su_key, su_row in sb_uid.items():
        by_uid.setdefault(su_key, su_row)


def _resolve_enriched_source(
    src: str,
    matched: Mapping[str, Any] | None,
    raw_u: str,
    bare_u: str,
    input_tables: Mapping[str, str],
    by_key: Mapping[tuple[str, str], dict[str, Any]],
    src_canon_map: Mapping[str, str],
) -> str:
    if src:
        return src
    if matched is None:
        return ""
    if raw_ms := str(matched.get("source_dataset") or "").strip():
        cs = canonical_source_name(raw_ms.lower())
        return src_canon_map.get(cs, raw_ms)
    for tbl_src in input_tables:
        if by_key.get((tbl_src, raw_u)) is matched or by_key.get((tbl_src, bare_u)) is matched:
            cs = canonical_source_name(tbl_src.strip().lower())
            return src_canon_map.get(cs, tbl_src)
    return next(iter(input_tables), "") if len(input_tables) == 1 else ""


def _enrich_cluster_records(
    con: DuckCon,
    store: ProjectStore,
    records: list[dict[str, Any]],
    *,
    uid_col: str = "unique_id",
    cfg: Mapping[str, Any] | None = None,
    is_multisource: bool | None = None,
) -> list[dict[str, Any]]:
    if not records or len(records[0]) > 3 or not any(r.get(uid_col) is not None for r in records):
        return records
    eff_cfg = dict(cfg if cfg is not None else store.read_config())
    src_canon_map = _configured_source_canon_map(eff_cfg)
    eff_srcs = eff_cfg.get("sources") or ()
    eff_ms = (
        (
            any(bool(r.get("source_dataset")) for r in records)
            or (bool(eff_srcs) and resolve_link_type(eff_cfg, len(eff_srcs)) != "dedupe_only")
        )
        if is_multisource is None
        else is_multisource
    )
    parsed = [
        _split_cluster_rec_uid(
            str(r.get(uid_col, "")), r.get("source_dataset"), is_multisource=eff_ms, src_canon_map=src_canon_map
        )
        for r in records
    ]
    lookup_uids = list(
        dict.fromkeys(
            u
            for r, (src, bare_u) in zip(records, parsed, strict=True)
            if r.get(uid_col) is not None
            for u in (
                (str(r[uid_col]), bare_u, f"{src}:{bare_u}")
                if src and bare_u != str(r[uid_col])
                else (str(r[uid_col]), bare_u)
            )
        )
    )
    input_tables = _resolve_enrich_tables(con, eff_cfg, eff_srcs)
    by_key, by_uid, _ = fetch_records_by_uids(con, input_tables, lookup_uids, skip_internal_cols=True, cfg=eff_cfg)
    _merge_shadowed_enrich_records(con, input_tables, lookup_uids, eff_cfg, by_key, by_uid)
    if not by_uid:
        return records
    by_key_ci: dict[tuple[str, str], dict[str, Any]] = {}
    for (k_src, k_uid), v in by_key.items():
        by_key_ci.setdefault((k_src.lower(), k_uid), v)
        cs = canonical_source_name(str(k_src or "").strip().lower())
        by_key_ci.setdefault((src_canon_map.get(cs, cs).lower(), k_uid), v)
    out: list[dict[str, Any]] = []
    for rec, (src, bare_u) in zip(records, parsed, strict=True):
        raw_u = str(rec.get(uid_col, ""))
        matched = (
            (
                by_key.get((src, bare_u))
                or by_key.get((src, raw_u))
                or by_key_ci.get((src.lower(), bare_u))
                or by_key_ci.get((src.lower(), raw_u))
                or by_uid.get(bare_u)
                or by_uid.get(raw_u)
            )
            if src
            else (by_uid.get(raw_u) or by_uid.get(bare_u))
        )
        extra = {k: v for k, v in (matched or {}).items() if k not in (uid_col, "unique_id", "source_dataset")}
        resolved_src = _resolve_enriched_source(src, matched, raw_u, bare_u, input_tables, by_key, src_canon_map)
        norm_rec = {**rec, **({"source_dataset": resolved_src} if resolved_src else {})}
        out.append({**extra, **norm_rec})
    return out
