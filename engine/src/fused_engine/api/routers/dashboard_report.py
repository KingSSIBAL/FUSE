"""Round history, holdout summary, UK RAP lineage, and offline Markdown/HTML report builders for Dashboard."""

from __future__ import annotations

import contextlib
import html
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from sqlalchemy import func, select, text

from fused_engine.api.deps import write_safe_text_export
from fused_engine.api.routers.dashboard_holdout import (
    HoldoutEvalContext,
    compute_holdout_evaluation,
    compute_kish_effective_n,
    resolve_holdout_evaluation_context,
    resolve_single_holdout_src,
)
from fused_engine.api.routers.dashboard_stats import (
    build_ci95,
    extract_holdout_bounds_and_cis,
    round_f1_and_delta,
    safe_float,
)
from fused_engine.schemas.review_outputs import EvaluationLineageSummary, HoldoutMetricsSummary, ReviewRoundHistoryItem
from fused_engine.sqlutil import build_uk_rap_provenance, match_weight_to_probability
from fused_engine.storage.models import Label, LabelSet, ModelVersion, ReviewRound, version_variants

if TYPE_CHECKING:
    from fused_engine.schemas import BenchmarkErrorPair
    from fused_engine.schemas.review_outputs import ClusterMetricsDetailResponse, DashboardKpisResponse
    from fused_engine.storage.store import ProjectStore


def _model_version_lookup(session: Any) -> dict[str, ModelVersion]:
    out: dict[str, ModelVersion] = {}
    for m in session.scalars(select(ModelVersion)).all():
        for v in version_variants(str(m.version)):
            out.setdefault(v, m)
    return out


def _count_round_labels(session: Any) -> dict[str, int]:
    try:
        rows = session.execute(
            text(
                "SELECT round_id, COUNT(*) FROM labels_current WHERE round_id IS NOT NULL AND clerical_match_score IS NOT NULL GROUP BY round_id"
            )
        ).all()
    except Exception:
        rows = session.execute(
            select(Label.round_id, func.count(Label.id))
            .where(Label.round_id.is_not(None), Label.clerical_match_score.is_not(None))
            .group_by(Label.round_id)
        ).all()
    return {str(rid): int(cnt) for rid, cnt in rows if rid}


def _build_round_history_item(
    idx: int,
    rr: ReviewRound,
    ls_kinds: Mapping[str, str],
    lbl_counts: Mapping[str, int],
    mv_map: Mapping[str, ModelVersion],
) -> ReviewRoundHistoryItem:
    kind = ls_kinds.get(rr.label_set_id)
    is_ho = kind == "holdout" or bool(
        isinstance(rr.metrics_delta_json, Mapping) and rr.metrics_delta_json.get("kind") == "holdout_4band"
    )
    out_ver = str(rr.model_out_version) if rr.model_out_version else None
    out_f1, delta_f1 = round_f1_and_delta(
        mv_map.get(str(rr.model_in_version)), mv_map.get(out_ver) if out_ver else None, out_ver is not None
    )
    return ReviewRoundHistoryItem(
        round_id=str(rr.id),
        round_number=idx,
        label_set_id=str(rr.label_set_id),
        label_set_kind=kind or ("holdout" if is_ho else None),
        is_holdout=is_ho,
        status=str(rr.status or "in_progress"),
        model_in_version=str(rr.model_in_version),
        model_out_version=out_ver,
        labeled_count=lbl_counts.get(str(rr.id), 0),
        pool_pair_flips=rr.pool_pair_flips,
        pool_flip_rate=rr.pool_flip_rate,
        f1=out_f1,
        delta_f1=delta_f1,
        started_at=rr.started_at.isoformat(),
        finished_at=rr.finished_at.isoformat() if rr.finished_at else None,
    )


def build_round_history(session: Any) -> list[ReviewRoundHistoryItem]:
    rounds = list(session.scalars(select(ReviewRound).order_by(ReviewRound.started_at.asc())).all())
    if not rounds:
        return []
    ls_kinds = {str(s.id): str(s.kind) for s in session.scalars(select(LabelSet)).all()}
    lbl_counts = _count_round_labels(session)
    mv_map = _model_version_lookup(session)
    return [_build_round_history_item(idx, rr, ls_kinds, lbl_counts, mv_map) for idx, rr in enumerate(rounds, start=1)]


def resolve_report_holdout_contexts(
    session: Any, mode: str, rid: str | None, mv_blocking_hash: str | None, cur_row_counts: Mapping[str, int] | None
) -> tuple[HoldoutEvalContext | None, HoldoutEvalContext | None]:
    if mode == "auto" and rid is None:
        fresh_ctx = resolve_holdout_evaluation_context(
            session,
            holdout_round_id=None,
            mv_blocking_hash=mv_blocking_hash,
            cur_row_counts=cur_row_counts,
            skip_stale=True,
        )
        ho_ctx = fresh_ctx or resolve_holdout_evaluation_context(
            session,
            holdout_round_id=None,
            mv_blocking_hash=mv_blocking_hash,
            cur_row_counts=cur_row_counts,
            skip_stale=False,
        )
        return ho_ctx, fresh_ctx
    ho_ctx = resolve_holdout_evaluation_context(
        session,
        holdout_round_id=rid,
        mv_blocking_hash=mv_blocking_hash,
        cur_row_counts=cur_row_counts,
        skip_stale=False,
    )
    err_ctx = ho_ctx if (mode == "holdout" or (ho_ctx is not None and not ho_ctx.stale)) else None
    return ho_ctx, err_ctx


def _holdout_summary_from_metrics(
    holdout_ctx: HoldoutEvalContext, ho_m: Mapping[str, Any], single_src: str | None
) -> HoldoutMetricsSummary:
    f1_v = safe_float(ho_m.get("f1", 0.0))
    raw_ci = ho_m.get("f1_ci95")
    ci_v = safe_float(raw_ci) if isinstance(raw_ci, (int, float)) and math.isfinite(float(raw_ci)) else None
    m_lo, m_hi, prec_ci, rec_ci = extract_holdout_bounds_and_cis(ho_m, True, holdout_ctx.n_unsure)
    return HoldoutMetricsSummary(
        round_id=holdout_ctx.round_id,
        label_set_id=holdout_ctx.label_set_id,
        sample_size=len(holdout_ctx.rows),
        effective_sample_size=compute_kish_effective_n(holdout_ctx, single_src),
        precision=safe_float(ho_m.get("precision", 0.0)),
        recall=safe_float(ho_m.get("recall", 0.0)),
        f1=f1_v,
        f1_ci95=ci_v,
        ci_95=build_ci95(f1_v, ci_v, ho_m),
        cutpoints=[float(c) for c in holdout_ctx.cutpoints],
        band_populations=[int(p) for p in holdout_ctx.band_populations],
        response_rate=holdout_ctx.response_rate,
        n_unsure=holdout_ctx.n_unsure,
        f1_manski_lower=m_lo,
        f1_manski_upper=m_hi,
        precision_ci_95=prec_ci,
        recall_ci_95=rec_ci,
        holdout_stale=holdout_ctx.stale,
        holdout_stale_reason=holdout_ctx.stale_reason,
    )


def build_holdout_summary(
    store: ProjectStore,
    mv: ModelVersion | None,
    cfg: Mapping[str, Any],
    holdout_ctx: HoldoutEvalContext | None,
    threshold_w: float,
    *,
    con: Any = None,
    precomputed_metrics: Mapping[str, float] | None = None,
    single_src: str | None = None,
) -> HoldoutMetricsSummary | None:
    if holdout_ctx is None or not holdout_ctx.rows:
        return None
    if precomputed_metrics is not None:
        eff_src = (
            single_src
            if single_src is not None
            else (resolve_single_holdout_src(con, cfg) if con is not None else None)
        )
        return _holdout_summary_from_metrics(holdout_ctx, precomputed_metrics, eff_src)
    if con is not None:
        with contextlib.suppress(Exception):
            _, ho_m, _, _ = compute_holdout_evaluation(con, store, mv, cfg, holdout_ctx, threshold_w=threshold_w)
            eff_src = single_src if single_src is not None else resolve_single_holdout_src(con, cfg)
            return _holdout_summary_from_metrics(holdout_ctx, ho_m, eff_src)
        return None
    with contextlib.suppress(Exception), contextlib.closing(store.get_duckdb_cursor()) as local_con:
        _, ho_m, _, _ = compute_holdout_evaluation(local_con, store, mv, cfg, holdout_ctx, threshold_w=threshold_w)
        return _holdout_summary_from_metrics(holdout_ctx, ho_m, resolve_single_holdout_src(local_con, cfg))
    return None


def build_report_lineage(
    cfg: Mapping[str, Any], mv: ModelVersion | None, threshold_w: float
) -> EvaluationLineageSummary:
    prov = build_uk_rap_provenance(dict(cfg), seed=mv.seed if mv is not None else None)
    prob_val = match_weight_to_probability(threshold_w, clamp=60.0)
    return EvaluationLineageSummary(
        standard="GUILD",
        uk_rap_standard=str(prov["standard"]),
        model_version=mv.version if mv else None,
        model_kind=mv.kind if mv else None,
        is_applied=bool(mv.applied) if mv else False,
        threshold_weight=round(threshold_w, 4),
        threshold_probability=round(safe_float(prob_val), 6),
        settings_hash16=str(prov["settings_hash16"]),
        seed=int(prov["seed"]),
        splink_version=str(prov["splink_version"]),
        duckdb_version=str(prov["duckdb_version"]),
    )


def render_markdown_report(
    generated_at: str,
    project_name: str,
    link_mode: str,
    kpis: DashboardKpisResponse,
    cm: ClusterMetricsDetailResponse,
    ho: HoldoutMetricsSummary | None,
    lineage: EvaluationLineageSummary,
    total_errors: int,
    blind_locked: bool,
) -> str:
    lines = [
        f"# FUSE Evaluation Report — {project_name}",
        "",
        f"- **Generated (UTC):** `{generated_at}`",
        f"- **Link Mode:** `{link_mode}`",
        f"- **Model Version:** `{lineage.model_version or 'none'}` (`hash16={lineage.settings_hash16}`, `seed={lineage.seed}`)",
        f"- **Decision Threshold:** `{lineage.threshold_weight:+.2f}` (`p={lineage.threshold_probability:.4f}`)",
        f"- **Evaluation Source:** `{kpis.evaluation_source}`",
        "",
        "## Pairwise & B-Cubed Accuracy KPIs",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Pairwise Precision | {kpis.precision:.4f} |",
        f"| Pairwise Recall | {kpis.recall:.4f} |",
        f"| Pairwise F1 | {kpis.f1:.4f} |",
        f"| Pairwise F0.5 / F2 | {kpis.f0_5:.4f} / {kpis.f2:.4f} |",
        f"| MCC / PR-AUC | {kpis.mcc:.4f} / {kpis.pr_auc:.4f} |",
        f"| Extended B-Cubed P / R / F1 | {kpis.b3_precision:.4f} / {kpis.b3_recall:.4f} / {kpis.b3_f1:.4f} |",
        "",
        "## Cluster & Graph Summary",
        "",
        f"- **Total Records:** {kpis.total_records:,}",
        f"- **Resolved Clusters:** {cm.total_clusters:,} (Singletons: {cm.singletons:,}, Max Size: {cm.max_cluster_size:,})",
        f"- **Mean Cluster Density:** {cm.density_summary.mean_density:.4f}",
    ]
    if ho is not None:
        ci_txt = (
            f" ±{ho.f1_ci95:.4f}"
            if ho.f1_ci95 is not None
            else (f" [{ho.ci_95.lower:.4f}, {ho.ci_95.upper:.4f}]" if ho.ci_95 is not None else "")
        )
        lines.extend(
            [
                "",
                "## Horvitz-Thompson Stratified Holdout",
                "",
                f"- **Holdout F1:** {ho.f1:.4f}{ci_txt} (`n={ho.sample_size}`, `n_eff={ho.effective_sample_size}`)",
            ]
        )
    if blind_locked:
        lines.extend(
            [
                "",
                "> **Blind Holdout Lock Active:** Pairwise error drill-down is omitted until holdout annotation completes.",
            ]
        )
    else:
        lines.extend(["", f"- **Total Benchmark Discrepancy Pairs:** {total_errors:,}"])
    return "\n".join(lines) + "\n"


def _format_html_holdout_block(ho: HoldoutMetricsSummary | None) -> str:
    if ho is None:
        return ""
    ci_str = (
        f" &plusmn; {ho.f1_ci95:.4f}"
        if ho.f1_ci95 is not None
        else (f" [{ho.ci_95.lower:.4f}, {ho.ci_95.upper:.4f}]" if ho.ci_95 is not None else "")
    )
    return f"<section><h2>Horvitz-Thompson Holdout</h2><p>F1: <strong>{ho.f1:.4f}{ci_str}</strong> (P={ho.precision:.4f}, R={ho.recall:.4f}, n={ho.sample_size})</p></section>"


def _format_html_errors_block(errors: Sequence[BenchmarkErrorPair], blind_locked: bool) -> str:
    if blind_locked:
        return "<p class='notice'>Blind holdout lock active: pairwise error records hidden.</p>"
    esc = html.escape
    err_rows = "".join(
        f"<tr><td>{esc(e.src_l)}:{esc(e.left_id)}</td><td>{esc(e.src_r)}:{esc(e.right_id)}</td><td>{esc(e.error_type)}</td><td>{e.match_weight:.2f}</td></tr>"
        for e in errors[:25]
    )
    if not err_rows:
        return ""
    return f"<section><h2>Top Discrepancy Pairs</h2><table><thead><tr><th>Left</th><th>Right</th><th>Type</th><th>Weight</th></tr></thead><tbody>{err_rows}</tbody></table></section>"


def render_offline_html_report(
    generated_at: str,
    project_name: str,
    link_mode: str,
    kpis: DashboardKpisResponse,
    cm: ClusterMetricsDetailResponse,
    ho: HoldoutMetricsSummary | None,
    lineage: EvaluationLineageSummary,
    errors: Sequence[BenchmarkErrorPair],
    blind_locked: bool,
) -> str:
    esc = html.escape
    ho_block = _format_html_holdout_block(ho)
    err_block = _format_html_errors_block(errors, blind_locked)
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>FUSE Evaluation Report - {esc(project_name)}</title>"
        "<style>body{font-family:system-ui,-apple-system,sans-serif;margin:2rem;color:#0f172a;background:#fff;line-height:1.5}"
        "table{border-collapse:collapse;width:100%;margin-top:.5rem}th,td{border:1px solid #cbd5e1;padding:.4rem .6rem;text-align:left;font-size:.875rem}"
        "th{background:#f8fafc}.meta{color:#475569;font-size:.875rem}.notice{color:#c2410c;font-weight:600}</style></head><body>"
        f"<h1>FUSE Evaluation Report &mdash; {esc(project_name)}</h1>"
        f"<p class='meta'>Generated {esc(generated_at)} &middot; Mode: {esc(link_mode)} &middot; Model: {esc(lineage.model_version or 'none')} &middot; UK RAP {esc(lineage.uk_rap_standard)} ({esc(lineage.settings_hash16)})</p>"
        "<section><h2>Accuracy KPIs</h2><table><thead><tr><th>Metric</th><th>Score</th></tr></thead><tbody>"
        f"<tr><td>Pairwise Precision / Recall / F1</td><td>{kpis.precision:.4f} / {kpis.recall:.4f} / {kpis.f1:.4f}</td></tr>"
        f"<tr><td>Extended B-Cubed P / R / F1</td><td>{kpis.b3_precision:.4f} / {kpis.b3_recall:.4f} / {kpis.b3_f1:.4f}</td></tr>"
        f"<tr><td>MCC / PR-AUC</td><td>{kpis.mcc:.4f} / {kpis.pr_auc:.4f}</td></tr>"
        f"<tr><td>Clusters / Records / Mean Density</td><td>{cm.total_clusters:,} / {kpis.total_records:,} / {cm.density_summary.mean_density:.4f}</td></tr>"
        f"</tbody></table></section>{ho_block}{err_block}</body></html>"
    )


def maybe_write_report_dest(
    destination_path: str | None,
    report_format: Literal["html", "md"] | None,
    html_rep: str,
    md_rep: str,
    store: ProjectStore,
) -> None:
    if destination_path is None:
        return
    eff_fmt: Literal["html", "md"] = report_format or (
        "md" if destination_path.strip().lower().endswith(".md") else "html"
    )
    allowed = (".md",) if eff_fmt == "md" else (".html", ".htm")
    write_safe_text_export(
        destination_path,
        allowed,
        md_rep if eff_fmt == "md" else html_rep,
        store,
        error_code="INVALID_REPORT_DESTINATION",
    )
