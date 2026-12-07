"""4-band holdout benchmark discovery, non-holdout seen-pair exclusion, and job execution."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from fused_engine import blocking as bc
from fused_engine import sqlutil as su
from fused_engine.errors import FuseProblemError
from fused_engine.predict import compute_blocking_hash, scored_files_cover_cutpoint
from fused_engine.storage.database import retriable_uow
from fused_engine.storage.models import Label, LabelSet, ModelVersion, ReviewRound, _uuid7_str

from .label_tokens import _strip_quarantine_side, known_token_sources, parse_review_pair_token
from .model_registry import _tr_pkg, _version_dir_candidates, is_finite_num

if TYPE_CHECKING:
    from collections.abc import Iterable

    from fused_engine.schemas import JobContext
    from fused_engine.storage.store import ProjectStore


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
