"""Review pair token parsing, holdout quarantine filtering, and retrain label row queries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from sqlalchemy import select, text

from fused_engine import sqlutil as su
from fused_engine.errors import FuseProblemError
from fused_engine.storage.models import LabelSet, Meta, ReviewRound

from .model_registry import is_finite_num

if TYPE_CHECKING:
    from collections.abc import Iterable

    from sqlalchemy.orm import Session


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
        "SELECT unique_id_l, source_dataset_l, unique_id_r, source_dataset_r, clerical_match_score, queue_source, __prio FROM ("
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
            "clerical_match_score": float(r[4]) if is_finite_num(r[4]) else None,
            "queue_source": None if r[5] is None else str(r[5]),
            "_prio": int(r[6]),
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
