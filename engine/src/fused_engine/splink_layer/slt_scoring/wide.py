"""On-demand wide pairwise scoring and waterfall chart generation."""

from __future__ import annotations

import contextlib
import logging
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from fused_engine.splink_layer import _compat as _c
from fused_engine.splink_layer.charts import normalize_splink_chart_spec
from fused_engine.splink_layer.slt_scoring.typing_batch import (
    _extract_model_columns,
    _pkg_attr,
    _score_typed_batch,
    _wide_linker,
)
from fused_engine.sqlutil import canonical_source_name, resolve_unique_id_col

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    import duckdb
    from splink import Linker

type _Rec = dict[str, Any]
type _Con = duckdb.DuckDBPyConnection

logger = logging.getLogger(__name__)


def _finite_score(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _format_waterfall_spec(th: _Rec, num_recs: int) -> _Rec:
    if "height" in th:
        th["height"] = 210
    for ly in th.get("layer", ()) if isinstance(th.get("layer"), list) else ():
        if isinstance(ly, dict) and "height" in ly:
            ly["height"] = 210
    ps = th.get("params")
    for p in ps if (num_recs <= 1 and isinstance(ps, list)) else ():
        if isinstance(p, dict) and p.get("name") == "record_number":
            p.pop("bind", None)
    return th


def score_pair_waterfall(linker: Linker, record_l: _Rec, record_r: _Rec) -> _Rec:
    eff_lnk = _c.clone_linker_with_settings(
        linker, retain_matching_columns=True, retain_intermediate_calculation_columns=True
    )
    pad = dict.fromkeys(record_l.keys() | record_r.keys())
    rec_l, rec_r = {**pad, **record_l}, {**pad, **record_r}
    res = None
    score_batch = _pkg_attr("_score_typed_batch", _score_typed_batch)
    try:
        if _c.linker_has_comparisons(eff_lnk):
            res = score_batch(eff_lnk, [rec_l], [rec_r], single=True)
            recs = res.as_record_list()
        else:
            mw, mp = _c.linker_prior_mw_mp(eff_lnk)
            uc, _ = _c.linker_uid_and_src_cols(eff_lnk, default_src=None)
            recs = [
                {
                    "match_weight": mw,
                    "match_probability": mp,
                    f"{uc}_l": rec_l.get(uc, 0),
                    f"{uc}_r": rec_r.get(uc, 1),
                    **{f"{k}_l": v for k, v in rec_l.items()},
                    **{f"{k}_r": v for k, v in rec_r.items()},
                }
            ]
        return _format_waterfall_spec(
            normalize_splink_chart_spec(eff_lnk.visualisations.waterfall_chart(recs)), len(recs)
        )
    finally:
        _c.drop_sdfs(res)


def _pick_rec(rec: _Rec, col: str) -> Any:
    if col in rec and rec[col] is not None:
        return rec[col]
    clow = col.lower()
    return next((v for k, v in rec.items() if k.lower() == clow and v is not None), None)


def _collect_cfg_uid_hints(project_cfg: Mapping[str, Any], cfg_by_src: dict[str, str], extras: list[str]) -> None:
    for s in project_cfg.get("sources") or ():
        if isinstance(s, Mapping) and isinstance(su := s.get("unique_id_col"), str) and (pk := su.strip()):
            extras.append(pk)
            for k in ("name", "alias"):
                if isinstance(v := s.get(k), str) and v.strip():
                    cfg_by_src[canonical_source_name(v.strip().lower())] = pk
    if isinstance(top := project_cfg.get("unique_id_column_name"), str) and top.strip():
        extras.append(top.strip())


def _wide_uid_hints(
    con: _Con, project_cfg: Mapping[str, Any] | None, input_tables: Any
) -> tuple[dict[str, str], dict[str, str], list[str]]:
    cfg_by_src: dict[str, str] = {}
    tbl_by_src: dict[str, str] = {}
    extras: list[str] = []
    if isinstance(project_cfg, Mapping):
        _collect_cfg_uid_hints(project_cfg, cfg_by_src, extras)
    if isinstance(input_tables, Mapping):
        for alias, tbl in input_tables.items():
            if isinstance(tbl, str):
                pk = resolve_unique_id_col(con, tbl, project_cfg, source_name=str(alias))
                if _c.is_id_like_col(pk):
                    tbl_by_src.setdefault(canonical_source_name(str(alias).strip().lower()), pk)
                    extras.append(pk)
    return cfg_by_src, tbl_by_src, list(dict.fromkeys(extras))


def _resolve_wide_uid(
    rec: _Rec, idx: int, uc: str, sc: str, cfg_by_src: dict[str, str], tbl_by_src: dict[str, str], extras: list[str]
) -> Any:
    src_val = v if (v := _pick_rec(rec, sc)) is not None else _pick_rec(rec, "source_dataset")
    src_canon = canonical_source_name(src_val.strip().lower()) if isinstance(src_val, str) and src_val.strip() else ""
    if src_canon and (pk := cfg_by_src.get(src_canon)) and (val := _pick_rec(rec, pk)) is not None:
        return val
    if (val := _pick_rec(rec, uc)) is not None:
        return val
    if src_canon and (pk := tbl_by_src.get(src_canon)) and (val := _pick_rec(rec, pk)) is not None:
        return val
    for pk in extras:
        if (val := _pick_rec(rec, pk)) is not None:
            return val
    return idx


def _canon_keys(uc: str, *iterables: Iterable[str]) -> tuple[list[str], dict[str, str]]:
    cmap: dict[str, str] = {uc.lower(): uc}
    for it in iterables:
        for k in it:
            cmap.setdefault(k.lower(), k)
    return sorted(cmap.values()), cmap


def _canon_rec(rec: _Rec, cmap: dict[str, str]) -> _Rec:
    out: _Rec = {}
    for k, v in rec.items():
        ck = cmap.get(k.lower(), k)
        if ck not in out or v is not None:
            out[ck] = v
    return out


def score_pair_waterfall_from_settings(
    con: _Con, settings: _Rec, temp_dir: Path | str | None, record_l: _Rec, record_r: _Rec, **kw: Any
) -> _Rec:
    uc = str(settings.get("unique_id_column_name") or "unique_id")
    ks, cmap = _canon_keys(uc, record_l, record_r, _extract_model_columns(settings))
    pad = dict.fromkeys(ks)
    project_cfg = kw.get("cfg") if isinstance(kw.get("cfg"), Mapping) else None
    wide_ctx = _pkg_attr("_wide_linker", _wide_linker)
    waterfall_fn = _pkg_attr("score_pair_waterfall", score_pair_waterfall)
    with wide_ctx(con, settings, temp_dir, ks, kw.get("input_tables"), project_cfg=project_cfg) as lnk:
        res: _Rec = waterfall_fn(lnk, {**pad, **_canon_rec(record_l, cmap)}, {**pad, **_canon_rec(record_r, cmap)})
        return res


def _score_wide_microbatches(
    lnk: Linker, canon_pairs: Sequence[tuple[_Rec, _Rec]], pad: _Rec, uc: str
) -> dict[tuple[str, str], _Rec]:
    scored: dict[tuple[str, str], _Rec] = {}
    if not _c.linker_has_comparisons(lnk):
        mw, mp = _c.linker_prior_mw_mp(lnk)
        for j, (clr, crr) in enumerate(canon_pairs):
            scored[(f"__fuse_l_{j}", f"__fuse_r_{j}")] = {
                "match_weight": mw,
                "match_probability": mp,
                **{f"{k}_l": v for k, v in clr.items()},
                **{f"{k}_r": v for k, v in crr.items()},
            }
        return scored
    score_batch = _pkg_attr("_score_typed_batch", _score_typed_batch)
    for i in range(0, len(canon_pairs), 20):
        chk = canon_pairs[i : i + 20]
        l_in = [{**pad, **clr, uc: f"__fuse_l_{j}"} for j, (clr, _) in enumerate(chk, start=i)]
        r_in = [{**pad, **crr, uc: f"__fuse_r_{j}"} for j, (_, crr) in enumerate(chk, start=i)]
        df = None
        try:
            df = score_batch(lnk, l_in, r_in)
            for rec in df.as_record_list():
                scored[(str(rec.get(f"{uc}_l", "")), str(rec.get(f"{uc}_r", "")))] = dict(rec)
        except Exception as e:
            logger.debug("Micro-batch score_pairs failed at %d: %s", i, e)
        finally:
            _c.drop_sdfs(df)
    return scored


def _merge_scored_wide_pair(row: _Rec, lr: _Rec, rr: _Rec, sc: str, uc: str, uid_l: Any, uid_r: Any) -> _Rec:
    for sfx, rec in (("_l", lr), ("_r", rr)):
        for k, v in rec.items():
            row.setdefault(f"{k}{sfx}", v)
        for sk_base in dict.fromkeys(("source_dataset", sc)):
            sk = f"{sk_base}{sfx}"
            if (sv := _pick_rec(rec, sk_base)) is not None:
                row[sk] = sv
            elif row.get(sk) == "new_record":
                row[sk] = None
    row[f"{uc}_l"], row[f"{uc}_r"] = uid_l, uid_r
    return row


def _prior_mw_mp_from_settings(settings: _Rec) -> tuple[float, float]:
    f = _finite_score(settings.get("probability_two_random_records_match"))
    p = max(1e-9, min(1.0 - 1e-9, f)) if f is not None else 0.0001
    return math.log2(p / (1.0 - p)), p


def score_pairs_wide(
    con: _Con, settings: _Rec, temp_dir: Path | str | None, pairs: Sequence[tuple[_Rec, _Rec]], **kw: Any
) -> list[_Rec]:
    if not pairs:
        return []
    uc = str(settings.get("unique_id_column_name") or "unique_id")
    sc = str(settings.get("source_dataset_column_name") or "source_dataset")
    keys, cmap = _canon_keys(uc, (k for lr, rr in pairs for k in (*lr, *rr)), _extract_model_columns(settings))
    pad = dict.fromkeys(keys)
    canon_pairs = [(_canon_rec(lr, cmap), _canon_rec(rr, cmap)) for lr, rr in pairs]
    project_cfg = kw.get("cfg") if isinstance(kw.get("cfg"), Mapping) else None
    input_tables = kw.get("input_tables")
    cfg_by_src, tbl_by_src, extras = _wide_uid_hints(con, project_cfg, input_tables)
    if not (settings.get("comparisons") or []):
        mw, mp = _prior_mw_mp_from_settings(settings)
        return [
            _merge_scored_wide_pair(
                {
                    "match_weight": mw,
                    "match_probability": mp,
                    **{f"{k}_l": v for k, v in clr.items()},
                    **{f"{k}_r": v for k, v in crr.items()},
                },
                lr,
                rr,
                sc,
                uc,
                _resolve_wide_uid(lr, idx, uc, sc, cfg_by_src, tbl_by_src, extras),
                _resolve_wide_uid(rr, idx, uc, sc, cfg_by_src, tbl_by_src, extras),
            )
            for idx, ((lr, rr), (clr, crr)) in enumerate(zip(pairs, canon_pairs, strict=True))
        ]
    wide_ctx = _pkg_attr("_wide_linker", _wide_linker)
    microbatch_fn = _pkg_attr("_score_wide_microbatches", _score_wide_microbatches)
    score_batch = _pkg_attr("_score_typed_batch", _score_typed_batch)
    with wide_ctx(con, settings, temp_dir, keys, input_tables, project_cfg=project_cfg) as lnk:
        scored = microbatch_fn(lnk, canon_pairs, pad, uc)
        out: list[_Rec] = []
        for idx, ((lr, rr), (clr, crr)) in enumerate(zip(pairs, canon_pairs, strict=True)):
            uid_l = _resolve_wide_uid(lr, idx, uc, sc, cfg_by_src, tbl_by_src, extras)
            uid_r = _resolve_wide_uid(rr, idx, uc, sc, cfg_by_src, tbl_by_src, extras)
            hit = scored.get((f"__fuse_l_{idx}", f"__fuse_r_{idx}")) or scored.get((str(uid_l), str(uid_r)))
            row, sr = (dict(hit) if hit is not None else {}), None
            if hit is None:
                with contextlib.suppress(Exception):
                    sr = score_batch(lnk, [{**pad, **clr}], [{**pad, **crr}], single=True)
                    if rl := sr.as_record_list():
                        row = dict(rl[0])
                _c.drop_sdfs(sr)
            out.append(_merge_scored_wide_pair(row, lr, rr, sc, uc, uid_l, uid_r))
        return out
