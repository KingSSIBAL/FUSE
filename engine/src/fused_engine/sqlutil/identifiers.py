"""SQL identifier quoting, source/link-type canonicalization, and column/ID resolution."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from sqlglot import exp

SAFE_IDENTIFIER_REGEX = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
TRUTH_COL_CANDIDATES: tuple[str, ...] = ("__fuse_truth_cluster", "cluster", "ground_truth", "rec_id", "__raw_rec_id")
_SRC_PFX_RE = re.compile(r"^(?:norm_|src_|input_)+", re.IGNORECASE)
_LINK_TYPE_MAP: dict[str, str] = {
    "dedupe": "dedupe_only",
    "dedupe_only": "dedupe_only",
    "link": "link_only",
    "link_only": "link_only",
    "link_and_dedupe": "link_and_dedupe",
    "link_dedupe": "link_and_dedupe",
}
_PAIR_META_PFXS = ("tf_", "gamma_", "bf_", "mw_")
_PAIR_SKIP_BASES = ("source_dataset", "join_key")


def unquote_identifier(name: str) -> str:
    raw: object = name
    s = raw.strip() if isinstance(raw, str) else ""
    q = len(s) >= 2 and ((s[0] == s[-1] and s[0] in '"`') or (s[0] == "[" and s[-1] == "]"))
    return s[1:-1].replace(s[0] * 2, s[0]) if q else s


def canonical_source_name(name: Any, *, lower: bool = False) -> str:
    raw = name if isinstance(name, str) else str(name or "")
    s = _SRC_PFX_RE.sub("", unquote_identifier(raw).strip())
    return s.lower() if lower else s


def escape_identifier(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"Identifier must be a string, got {type(name).__name__}")
    if "\x00" in name or not (u := unquote_identifier(name.strip())):
        raise ValueError("Invalid SQL identifier")
    return exp.to_identifier(u).sql(dialect="duckdb", identify=True)


def sql_str(val: str | Path | None) -> str:
    s = "" if val is None else (val.as_posix() if isinstance(val, Path) else str(val))
    if "\x00" in s:
        raise ValueError("SQL string literal cannot contain NUL bytes")
    return "NULL" if val is None else "'" + s.replace("'", "''") + "'"


def _canon_src_case_sql(base: str, source_canon_map: Mapping[str, str], *, lower: bool) -> str:
    lhs = base if lower else f"LOWER({base})"
    cases = " ".join(
        f"WHEN {lhs} = {sql_str(k.lower())} THEN {sql_str(v.lower() if lower else v)}"
        for k, v in source_canon_map.items()
    )
    return f"CASE {cases} ELSE {base} END"


def canon_src_sql(
    expr: str,
    source_canon_map: Mapping[str, str] | None = None,
    *,
    lower: bool = True,
    default_empty: str | None = "default",
) -> str:
    if not source_canon_map and lower and default_empty == "default" and expr.strip() == "'default'":
        return "'default'"
    val = (
        f"TRIM(COALESCE(CAST({expr} AS VARCHAR), ''))"
        if default_empty is not None
        else f"TRIM(CAST({expr} AS VARCHAR))"
    )
    norm = f"LOWER({val})" if lower else val
    stripped = f"regexp_replace({norm}, '^(?:norm_|src_|input_)+', '', 'i')"
    base = f"COALESCE(NULLIF({stripped}, ''), {sql_str(default_empty)})" if default_empty is not None else stripped
    return _canon_src_case_sql(base, source_canon_map, lower=lower) if source_canon_map else base


def qualify_uid_sql(col_expr: str, src_expr: str) -> str:
    u_str = f"CAST({col_expr} AS VARCHAR)"
    c_src = canon_src_sql(src_expr)
    pfx = f"split_part({u_str}, ':', 1)"
    rest = f"substr({u_str}, strpos({u_str}, ':') + 1)"
    c_pfx = canon_src_sql(pfx)
    return f"CASE WHEN {src_expr} IS NULL OR TRIM(CAST({src_expr} AS VARCHAR)) = '' THEN {u_str} WHEN strpos({u_str}, ':') > 0 AND TRIM({pfx}) != '' AND {c_pfx} = {c_src} THEN ({c_src} || ':' || {rest}) ELSE ({c_src} || ':' || {u_str}) END"


def injective_uid_sql(col_expr: str, src_expr: str, *, lower_src: bool = True) -> str:
    """Collision-free length-prefixed SQL composite key for `(source, uid)` pairs."""
    u_str = f"CAST({col_expr} AS VARCHAR)"
    s_raw = f"TRIM(CAST({src_expr} AS VARCHAR))"
    s_val = f"LOWER({s_raw})" if lower_src else s_raw
    s_part = f"CASE WHEN {src_expr} IS NULL THEN 'N:' ELSE 'S' || CAST(length({s_val}) AS VARCHAR) || ':' || {s_val} || ':' END"
    return f"CASE WHEN {col_expr} IS NULL THEN NULL ELSE ({s_part} || {u_str}) END"


def injective_pair_key_sql(u_expr: str, v_expr: str) -> str:
    """Collision-free unordered length-prefixed SQL pair key for two VARCHAR expressions."""
    u_s = f"COALESCE(CAST({u_expr} AS VARCHAR), '')"
    v_s = f"COALESCE(CAST({v_expr} AS VARCHAR), '')"
    lo = f"LEAST({u_s}, {v_s})"
    hi = f"GREATEST({u_s}, {v_s})"
    return f"(CAST(length({lo}) AS VARCHAR) || ':' || {lo} || ':' || {hi})"


def canonical_link_type(mode: Any, default: str = "dedupe_only") -> str:
    m = str(mode or "").strip().lower() or default
    return _LINK_TYPE_MAP.get(m, m)


def normalize_link_mode(mode: Any, default: str = "dedupe_only") -> str:
    m = str(mode or "").strip().lower() or default
    return "link_and_dedupe" if m == "link_dedupe" else m


def resolve_link_type(cfg: Any, num_tables: int) -> str:
    m = canonical_link_type((cfg if isinstance(cfg, Mapping) else {}).get("link_mode"))
    return "dedupe_only" if num_tables < 2 or m == "dedupe_only" else m


def reconcile_link_type(settings_or_lt: Any, cfg: Mapping[str, Any], num_tables: int) -> str:
    stored_lt = settings_or_lt.get("link_type") if isinstance(settings_or_lt, Mapping) else settings_or_lt
    if num_tables >= 2 and canonical_link_type(stored_lt) == "dedupe_only":
        return resolve_link_type(cfg, num_tables)
    return resolve_link_type({"link_mode": stored_lt or cfg.get("link_mode", "dedupe_only")}, num_tables)


def _resolve_primary_mapping(
    m0: dict[Any, Any], rs: set[str], others: list[dict[Any, Any]], shared_targets: set[str], other_cols: set[str]
) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in m0.items():
        if k is None or v is None:
            continue
        ks = str(k)
        vs = str(v)
        if ks != vs and ks in rs and (not others or vs in shared_targets or (other_cols and vs not in other_cols)):
            out[ks] = vs
    return out


def _resolve_secondary_mapping(
    m0: dict[Any, Any], s1: dict[Any, Any], rs: set[str], shared_targets: set[str]
) -> dict[str, str]:
    out: dict[str, str] = {}
    for mp, inv in ((m0, True), (s1.get("mapping"), False)):
        if not isinstance(mp, dict):
            continue
        for k, v in mp.items():
            if k is None or v is None:
                continue
            ks = str(k)
            vs = str(v)
            if not ks or not vs or ks == vs:
                continue
            if (inv and vs in rs and vs not in shared_targets) or (not inv and vs in rs and ks not in rs):
                out[vs] = ks
            elif not inv and ks in rs:
                out[ks] = vs
    return out


def resolve_source_column_mapping(sources: Any, source_name: str, raw_cols: Any) -> dict[str, str]:
    if not isinstance(sources, list) or not sources or not source_name:
        return {}
    cn = canonical_source_name(source_name)
    rs = set(raw_cols or ())
    p0 = sources[0] if isinstance(sources[0], dict) else {}
    mp0 = p0.get("mapping")
    m0: dict[Any, Any] = mp0 if isinstance(mp0, dict) else {}
    others = [s for s in sources[1:] if isinstance(s, dict)]
    shared_targets = {
        str(v) for s in others if isinstance(mp := s.get("mapping"), dict) for v in mp.values() if v is not None
    }
    other_cols = {str(c) for s in others for c in (s.get("columns") or ()) if c is not None}
    if str(p0.get("name", "")) == cn:
        return _resolve_primary_mapping(m0, rs, others, shared_targets, other_cols)
    s1 = next((s for s in others if str(s.get("name", "")) == cn), {})
    return _resolve_secondary_mapping(m0, s1, rs, shared_targets)


def format_mapped_select_cols(cols: list[str], column_mapping: Any = None) -> list[str]:
    mp = {str(k): str(v) for k, v in (column_mapping or {}).items() if k is not None and v}
    vc = [c for c in cols if c and isinstance(c, str)]
    mt, used, out = {v for k, v in mp.items() if k != v and k in vc}, set[str](), list[str]()
    for c in vc:
        if (c in mp or c not in mt) and (t := mp.get(c) or c) not in used:
            used.add(t)
            qc = escape_identifier(c)
            out.append(f"{qc} AS {escape_identifier(t)}" if t != c else qc)
    return out


def resolve_pair_id_col(
    cols: Sequence[str], side: str, *, preferred_uid: str | None = None, default: str | None = None
) -> str | None:
    lmap = {c.lower(): c for c in cols}
    sl = side.lower()
    other, sfx = ("r" if sl == "l" else "l"), f"_{sl}"
    cands: list[str] = [f"{preferred_uid.lower()}{sfx}"] if preferred_uid else []
    cands.extend((f"unique_id{sfx}", f"id{sfx}", f"uid{sfx}"))
    for k in cands:
        if k in lmap:
            return lmap[k]
    paired = [
        (cl, b, orig)
        for cl, orig in lmap.items()
        if cl.endswith(sfx)
        and (b := cl[:-2])
        and b not in _PAIR_SKIP_BASES
        and f"{b}_{other}" in lmap
        and not cl.startswith(_PAIR_META_PFXS)
    ]
    if hit := next((orig for _, b, orig in paired if b.endswith("_id")), None):
        return hit
    for b in ("pk", "key"):
        if (k := f"{b}{sfx}") in lmap and f"{b}_{other}" in lmap:
            return lmap[k]
    if (jk := f"join_key{sfx}") in lmap:
        return lmap[jk]
    return paired[0][2] if paired else default


def _match_table_col(name: Any, col_set: set[str], cm: dict[str, str]) -> str | None:
    if isinstance(name, str) and (s := name.strip()):
        return s if s in col_set else cm.get(s.lower())
    return None


def _resolve_cfg_unique_id(
    cfg: Mapping[str, Any], target_name: str, col_set: set[str], cm: dict[str, str]
) -> str | None:
    target_canon = canonical_source_name(target_name)
    srcs = [s for s in (cfg.get("sources") or ()) if isinstance(s, Mapping)]
    matched_no_uid, src_uids = False, list[str]()
    for s in srcs:
        uid = u.strip() if isinstance(u := s.get("unique_id_col"), str) and u.strip() else ""
        src_uids.append(uid)
        cands = [canonical_source_name(v) for k in ("name", "alias") if isinstance(v := s.get(k), str) and v.strip()]
        if target_canon in cands:
            if uid and (hit := _match_table_col(uid, col_set, cm)):
                return hit
            if not uid:
                matched_no_uid = True
    if (
        not matched_no_uid
        and srcs
        and all(src_uids)
        and len(set(src_uids)) == 1
        and (hit := _match_table_col(src_uids[0], col_set, cm))
    ):
        return hit
    return _match_table_col(cfg.get("unique_id_column_name"), col_set, cm)


def resolve_unique_id_col(
    con: Any, table_name: str, cfg: Mapping[str, Any] | None = None, *, source_name: str | None = None
) -> str:
    with suppress(Exception):
        if table_name and (
            rows := [str(r[0]) for r in con.execute(f"DESCRIBE {escape_identifier(table_name)}").fetchall()]
        ):
            col_set, cm = set(rows), {c.lower(): c for c in rows}
            if isinstance(cfg, Mapping) and (
                hit := _resolve_cfg_unique_id(cfg, source_name or table_name, col_set, cm)
            ):
                return hit
            return cm.get("unique_id") or cm.get("id") or rows[0]
    if isinstance(cfg, Mapping) and isinstance(top_uid := cfg.get("unique_id_column_name"), str) and top_uid.strip():
        return top_uid.strip()
    return "unique_id"


def preferred_uid_from_cfg(cfg: Mapping[str, Any]) -> str | None:
    top = str(cfg.get("unique_id_column_name") or "").strip()
    if top and top != "unique_id":
        return top
    uids = {
        str(s["unique_id_col"]).strip()
        for s in (cfg.get("sources") or ())
        if isinstance(s, dict) and s.get("unique_id_col") and str(s["unique_id_col"]).strip()
    }
    return (next(iter(uids)) if len(uids) == 1 else None) or (top or None)


def format_join_key_expr(
    uid_col: str | None,
    src_col: str | None,
    jk_col: str | None,
    side: str,
    *,
    multi_source: bool = False,
    quoted_alias: bool = True,
) -> str | None:
    jk = f"join_key_{side}"
    alias = escape_identifier(jk) if quoted_alias else jk
    if multi_source and src_col is not None and uid_col is not None and uid_col.lower() != jk:
        return f"concat(CAST({escape_identifier(src_col)} AS VARCHAR), '-__-', CAST({escape_identifier(uid_col)} AS VARCHAR)) AS {alias}"
    if uid_col is not None and uid_col.lower() != jk and (not multi_source or jk_col is None):
        return f"{escape_identifier(uid_col)} AS {alias}"
    return escape_identifier(jk_col) if jk_col is not None else None
