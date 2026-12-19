"""SLT clerical labelling tool HTML template rendering, row normalization, and postMessage bridge."""

from __future__ import annotations

import functools
import html
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fused_engine.splink_layer import _compat as _c
from fused_engine.splink_layer.slt_scoring.typing_batch import _SKIP_PFX, _extract_model_columns, _pkg_attr
from fused_engine.splink_layer.slt_scoring.wide import _finite_score
from fused_engine.sqlutil import resolve_resources_dir

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

type _Rec = dict[str, Any]

_SLT_SLOT_SPLIT_RE = re.compile(
    r"@@\{(pairwise_comparison_data|splink_settings_data|fuse_nonce|fuse_nonce_json|fuse_body_header|fuse_body_tail)\}"
)
_FUSE_SLT_CSS = (
    '<style id="fuse-slt-dark-theme">'
    ":root{--fuse-bg:#020617;--fuse-surface:#0F172A;--fuse-surface-alt:#1E293B;--fuse-border:#1E293B;"
    "--fuse-border-strong:#334155;--fuse-text:#F8FAFC;--fuse-text-muted:#94A3B8;--fuse-null:#64748B;"
    "--fuse-banner-bg:#0F172A;--fuse-banner-fg:#38BDF8;--fuse-focal-bg:#172554;--fuse-focal-border:#2563EB;"
    "--fuse-pred-bg:#134E4A;--fuse-pred-fg:#99F6E4;--fuse-exact-bg:rgba(13,148,136,0.22);--fuse-exact-fg:#CCFBF1;"
    "--fuse-fuzzy-bg:rgba(245,158,11,0.20);--fuse-fuzzy-fg:#FDE68A;--fuse-mismatch-bg:rgba(213,94,0,0.20);"
    "--fuse-mismatch-fg:#FED7AA}"
    "html.fuse-light,body.fuse-light{--fuse-bg:#F8FAFC;--fuse-surface:#FFFFFF;--fuse-surface-alt:#F1F5F9;"
    "--fuse-border:#E2E8F0;--fuse-border-strong:#CBD5E1;--fuse-text:#0F172A;--fuse-text-muted:#475569;"
    "--fuse-null:#64748B;--fuse-banner-bg:#F0FDFA;--fuse-banner-fg:#0F766E;--fuse-focal-bg:#EFF6FF;"
    "--fuse-focal-border:#2563EB;--fuse-pred-bg:#F0FDFA;--fuse-pred-fg:#0F766E;--fuse-exact-bg:#CCFBF1;"
    "--fuse-exact-fg:#115E59;--fuse-fuzzy-bg:#FEF3C7;--fuse-fuzzy-fg:#92400E;--fuse-mismatch-bg:#FFEDD5;"
    "--fuse-mismatch-fg:#9A3412}"
    "html,body{background-color:var(--fuse-bg)!important;color:var(--fuse-text)!important;padding:8px 12px!important;"
    'margin:0!important;overflow-x:hidden!important;overflow-y:auto!important;box-sizing:border-box!important;font-family:"Inter",system-ui,-apple-system,sans-serif!important}'
    "#slt-blind-banner{padding:6px 12px!important;margin-bottom:6px!important;border-radius:6px!important;"
    "background:var(--fuse-banner-bg)!important;border:1px solid var(--fuse-border)!important;color:var(--fuse-banner-fg)!important;font-size:12px!important}"
    "#outer_container,#observablehq-table-interface,#observablehq-table-interface>div{width:100%!important;max-width:100%!important;overflow:visible!important;box-sizing:border-box!important}"
    "h1,#observablehq-beta_header,#observablehq-blurb,#observablehq-existing_labels_csv,#observablehq-dl,#copy_labels_textarea,#beta-notice,#observablehq-checkboxes,#observablehq-show_splink_predictions_in_interface,#main-interface-table tr:first-child,.table_header.user_input_column,.col_clerical_match_score,.col_notes_input,.fuse-col-hidden{display:none!important}"
    "table#main-interface-table{width:100%!important;max-width:100%!important;table-layout:fixed!important;box-sizing:border-box!important;background-color:var(--fuse-surface)!important;color:var(--fuse-text)!important;border:1px solid var(--fuse-border)!important;border-radius:8px!important;overflow:hidden!important;font-size:13px!important;margin-bottom:0!important}"
    "#main-interface-table th,#main-interface-table td{padding:8px 10px!important;border-color:var(--fuse-border)!important;color:var(--fuse-text)!important;max-width:none!important;overflow-wrap:anywhere!important;word-break:break-word!important;white-space:normal!important}"
    "#main-interface-table td p{margin:0!important;color:inherit!important}"
    "#main-interface-table .table_header{border-bottom:1px solid var(--fuse-border-strong)!important;color:var(--fuse-text)!important}"
    ".table_header.splink_predictions_column{background-color:var(--fuse-pred-bg)!important;color:var(--fuse-pred-fg)!important}"
    ".table_header.source_data_column{background-color:var(--fuse-surface-alt)!important;color:var(--fuse-text-muted)!important;text-transform:uppercase!important;font-size:11px!important;letter-spacing:0.04em!important}"
    "#main-interface-table tr.original_record_row td.original_record_cell{background-color:var(--fuse-focal-bg)!important;color:var(--fuse-text)!important;font-weight:600!important;border-bottom:2px solid var(--fuse-focal-border)!important}"
    "#main-interface-table tr.potential_matches_spacer_row td{background-color:var(--fuse-bg)!important;color:var(--fuse-text-muted)!important;font-size:11px!important;font-weight:600!important;text-transform:uppercase!important;letter-spacing:0.05em!important;padding:6px 10px!important}"
    "#main-interface-table tr.potential_match_table_row td{background-color:var(--fuse-surface)!important;color:var(--fuse-text)!important;font-weight:500!important}"
    "#main-interface-table tr.potential_match_table_row td.fuse-cell-exact{background-color:var(--fuse-exact-bg)!important;color:var(--fuse-exact-fg)!important;font-weight:600!important}"
    "#main-interface-table tr.potential_match_table_row td.fuse-cell-fuzzy{background-color:var(--fuse-fuzzy-bg)!important;color:var(--fuse-fuzzy-fg)!important;font-weight:600!important}"
    "#main-interface-table tr.potential_match_table_row td.fuse-cell-mismatch{background-color:var(--fuse-mismatch-bg)!important;color:var(--fuse-mismatch-fg)!important;font-weight:500!important}"
    '.fuse-null-glyph{color:var(--fuse-null)!important;font-family:"JetBrains Mono",monospace!important;font-weight:400!important;opacity:0.85;user-select:none}'
    "body.scores-hidden .splink_predictions_column,body.scores-hidden .col_match_weight,body.scores-hidden .col_match_probability,body.scores-hidden .col_model_truth_status{display:none!important}"
    ".d3-tooltip{background:var(--fuse-surface)!important;color:var(--fuse-text)!important;border:1px solid var(--fuse-border-strong)!important;padding:8px 10px!important;border-radius:6px!important;box-shadow:0 10px 15px -3px rgba(0,0,0,0.35)!important;font-size:12px!important}"
    "</style>"
)
_GF1 = r"<link[^>]+fonts\.g(?:oogleapis|static)\.com[^>]*>"
_GF2 = r"@import\s+url\([^)]*fonts\.g(?:oogleapis|static)\.com[^)]*\);?"
# Upstream slt.js hardcodes "unique_id" in these two functions; inject unique_id_column_name instead.
_SLT_CUSTOM_UID_PATCHES: tuple[tuple[str, str], ...] = (
    (
        "function _table_cells_d3_data_mapper(splink_scores_filter){return(",
        "function _table_cells_d3_data_mapper(splink_scores_filter,unique_id_column_name){return(",
    ),
    ('let uid_col = "unique_id";', "let uid_col = unique_id_column_name;"),
    (
        'define("table_cells_d3_data_mapper", ["splink_scores_filter"], _table_cells_d3_data_mapper)',
        'define("table_cells_d3_data_mapper", ["splink_scores_filter","unique_id_column_name"], _table_cells_d3_data_mapper)',
    ),
    (
        "function _shade_potential_match_cells(original_row,white_green_colour_scale_match_prob,columns_to_highlight_similarity,white_green_colour_scale,leven,white_blue_colour_scale,transitive_highlight_width,padding_with_highlight,score_to_truth_status){return(",
        "function _shade_potential_match_cells(original_row,white_green_colour_scale_match_prob,columns_to_highlight_similarity,white_green_colour_scale,leven,white_blue_colour_scale,transitive_highlight_width,padding_with_highlight,score_to_truth_status,unique_id_column_name){return(",
    ),
    ('if (p_row["unique_id"] != row_id)', "if (p_row[unique_id_column_name] != row_id)"),
    (
        'define("shade_potential_match_cells", ["original_row","white_green_colour_scale_match_prob","columns_to_highlight_similarity","white_green_colour_scale","leven","white_blue_colour_scale","transitive_highlight_width","padding_with_highlight","score_to_truth_status"], _shade_potential_match_cells)',
        'define("shade_potential_match_cells", ["original_row","white_green_colour_scale_match_prob","columns_to_highlight_similarity","white_green_colour_scale","leven","white_blue_colour_scale","transitive_highlight_width","padding_with_highlight","score_to_truth_status","unique_id_column_name"], _shade_potential_match_cells)',
    ),
)


def _first_nonempty(r: _Rec, *keys: str, default: str) -> str:
    for k in keys:
        if (v := r.get(k)) is not None and v != "":
            return str(v)
    return default


def _slt_row(row: _Rec, uc: str, sc: str, pcols: set[str], hidden_low: frozenset[str] = frozenset()) -> _Rec:
    r = {
        k: v
        for k, v in row.items()
        if not k.startswith(("__row", "gamma_", "bf_"))
        and not (k.endswith(("_l", "_r")) and k[:-2].lower() in hidden_low)
    }
    r[f"{uc}_l"] = _first_nonempty(r, f"{uc}_l", "unique_id_l", "uid_l", default="0")
    r[f"{uc}_r"] = _first_nonempty(r, f"{uc}_r", "unique_id_r", "uid_r", default="0")
    if f"{sc}_l" in r or f"{sc}_r" in r or "source_dataset_l" in r:
        r[f"{sc}_l"] = _first_nonempty(r, f"{sc}_l", "source_dataset_l", default="default")
        r[f"{sc}_r"] = _first_nonempty(r, f"{sc}_r", "source_dataset_r", default="default")
    mw_val = _finite_score(r.get("match_weight"))
    mw = mw_val if mw_val is not None else 0.0
    r["match_weight"] = mw
    mp_val = _finite_score(r.get("match_probability"))
    fb_p = float(1.0 / (1.0 + (2.0 ** (-max(-50.0, min(50.0, mw))))))
    r["match_probability"] = mp_val if mp_val is not None else fb_p
    for col in pcols:
        for s in ("_l", "_r"):
            if r.get(key := f"{col}{s}") is None and not key.startswith("tf_"):
                r[key] = ""
    return r


def _swap_lr(k: str) -> str:
    return f"{k[:-2]}_r" if k.endswith("_l") else (f"{k[:-2]}_l" if k.endswith("_r") else k)


def _is_self_slt_row(r: _Rec, uc: str, sc: str) -> bool:
    same_u = str(r.get(f"{uc}_l", "")) == str(r.get(f"{uc}_r", ""))
    return same_u and (f"{sc}_l" not in r or str(r.get(f"{sc}_l", "")) == str(r.get(f"{sc}_r", "")))


def _strip_holdout_candidate_scores(recs: list[_Rec], uc: str, sc: str) -> list[_Rec]:
    return [
        r
        if _is_self_slt_row(r, uc, sc)
        else {
            k: v
            for k, v in r.items()
            if k.lower() not in {"match_weight", "match_probability"} and not k.lower().startswith(("bf_", "tf_"))
        }
        for r in recs
    ]


def _orient_slt_rows(
    cleaned: list[_Rec], uc: str, sc: str, pcols: set[str], hidden_low: frozenset[str]
) -> tuple[list[_Rec], list[_Rec]]:
    cnts: dict[tuple[str, str], int] = {}
    for r in cleaned:
        kl = (str(r.get(f"{sc}_l", "default")), str(r.get(f"{uc}_l", "")))
        kr = (str(r.get(f"{sc}_r", "default")), str(r.get(f"{uc}_r", "")))
        cnts[kl] = cnts.get(kl, 0) + 1
        if kr != kl:
            cnts[kr] = cnts.get(kr, 0) + 1
    fr = (str(cleaned[0].get(f"{sc}_r", "default")), str(cleaned[0].get(f"{uc}_r", "")))
    focal = max(cnts, key=lambda k: (cnts[k], k == fr))
    oriented: list[_Rec] = []
    self_rows: list[_Rec] = []
    for r in cleaned:
        if _is_self_slt_row(r, uc, sc):
            self_rows.append(r)
            continue
        kl = (str(r.get(f"{sc}_l", "default")), str(r.get(f"{uc}_l", "")))
        kr = (str(r.get(f"{sc}_r", "default")), str(r.get(f"{uc}_r", "")))
        oriented.append({_swap_lr(k): v for k, v in r.items()} if (kl == focal and kr != focal) else r)
    if not self_rows:
        sr = dict(oriented[0] if oriented else cleaned[0])
        sr.update({f"{k[:-2]}_l": sr[k] for k in list(sr) if k.endswith("_r")})
        sr["match_weight"] = 20.0
        sr["match_probability"] = 1.0
        self_rows.append(_slt_row(sr, uc, sc, pcols, hidden_low))
    return self_rows, oriented


def _normalize_slt_inputs(
    comparisons_recs: list[_Rec],
    settings: _Rec,
    hidden_columns: Iterable[str] = (),
    *,
    model_cols: Sequence[str] | None = None,
) -> tuple[list[_Rec], _Rec]:
    uc = str(settings.get("unique_id_column_name") or "unique_id")
    sc = str(settings.get("source_dataset_column_name") or "source_dataset")
    sn: _Rec = {
        "unique_id_column_name": uc,
        "source_dataset_column_name": sc,
        "link_type": str(settings.get("link_type") or "dedupe_only"),
        "comparisons": settings.get("comparisons") or [],
        "additional_columns_to_retain": settings.get("additional_columns_to_retain") or [],
        **settings,
    }
    mc_low = {c.lower() for c in (model_cols if model_cols is not None else _extract_model_columns(sn))}
    base_hidden = {"cluster", "ground_truth", "__fuse_truth_cluster", "__raw_rec_id"} | {
        str(c).strip().lower() for c in hidden_columns if c
    }
    hidden_low = frozenset(base_hidden - mc_low - {uc.lower(), sc.lower()})
    pcols = {uc}
    for r in comparisons_recs:
        pcols.update(
            k[:-2]
            for k in r
            if k.endswith(("_l", "_r")) and not k.startswith(_SKIP_PFX) and k[:-2].lower() not in hidden_low
        )
    if not (cleaned := [_slt_row(r, uc, sc, pcols, hidden_low) for r in comparisons_recs]):
        d0 = {f"{uc}_l": "0", f"{uc}_r": "0", "match_weight": 20.0, "match_probability": 1.0}
        d1 = {f"{uc}_l": "0", f"{uc}_r": "1", "match_weight": -10.0, "match_probability": 0.001}
        return [_slt_row(d0, uc, sc, pcols, hidden_low), _slt_row(d1, uc, sc, pcols, hidden_low)], sn
    self_rows, oriented = _orient_slt_rows(cleaned, uc, sc, pcols, hidden_low)
    same_src = any(str(r.get(f"{sc}_l", "d")) == str(r.get(f"{sc}_r", "d")) for r in oriented)
    if sn.get("link_type") == "link_only" and same_src:
        sn["link_type"] = "link_and_dedupe"
    return self_rows + oriented, sn


def _slt_bridge_js(
    n_json: str,
    ac_j: str,
    vc_j: str,
    uc_j: str,
    sc_j: str,
    po_j: str,
    *,
    initial_scores_visible: bool = False,
    holdout_locked: bool = False,
) -> str:
    hl_j = "true" if holdout_locked else "false"
    iv_j = "true" if initial_scores_visible and not holdout_locked else "false"
    return (
        f"const FUSE_HOLDOUT_LOCKED = {hl_j}; "
        f"const FUSE_PARENT_ORIGIN = {po_j}; "
        f"window.FUSE_NONCE = {n_json}; window.FUSE_SCORES_VISIBLE = FUSE_HOLDOUT_LOCKED ? false : Boolean({iv_j}); "
        f"window.FUSE_ALL_COLUMNS = {ac_j}; window.FUSE_VISIBLE_COLUMNS = {vc_j}; "
        f"const FUSE_UID_COL = {uc_j}, FUSE_SRC_COL = {sc_j}; "
        '(Array.isArray(window.pairwise_comparison_data_from_splink) ? window.pairwise_comparison_data_from_splink : []).forEach(r => { if (r && typeof r === "object") { if (typeof r.match_weight !== "number") r.match_weight = 0; if (typeof r.match_probability !== "number") r.match_probability = 0.5; } }); '
        "window.__fuse_output_data = Array.isArray(window.pairwise_comparison_data_from_splink) ? window.pairwise_comparison_data_from_splink.slice() : []; "
        "const emittedLabelScores = new Map(); let hasSeededInitialOutput = false, isEnhancingDom = false; "
        'function rowUid(row, side) { if (!row) return ""; const v = row[FUSE_UID_COL + "_" + side] ?? row["unique_id_" + side] ?? row["uid_" + side]; return v !== undefined && v !== null ? String(v) : ""; } '
        'function rowSrc(row, side) { if (!row) return "default"; const v = row[FUSE_SRC_COL + "_" + side] ?? row["source_dataset_" + side] ?? row["src_" + side]; return v !== undefined && v !== null && String(v) !== "" ? String(v) : "default"; } '
        "function enhanceSltTable() { if (isEnhancingDom) return; isEnhancingDom = true; try { "
        'const skip = ".col_clerical_match_score, .col_notes_input, .col_match_weight, .col_match_probability, .col_model_truth_status, .col_unique_id, .col_source_dataset"; '
        'document.querySelectorAll("#main-interface-table tr.original_record_row td.original_record_cell, #main-interface-table tr.potential_match_table_row td").forEach(td => { '
        'if (td.matches(skip) || td.classList.contains("col_" + FUSE_UID_COL) || td.classList.contains("col_" + FUSE_SRC_COL)) return; if (!td.querySelector(".fuse-null-glyph") && (!td.textContent || td.textContent.trim() === "")) td.innerHTML = \'<span class="fuse-null-glyph" aria-label="null">\\u2205</span>\'; '
        'if (td.parentElement && td.parentElement.classList.contains("potential_match_table_row")) { '
        'const rawBg = td.dataset.fuseOrigBg !== undefined ? td.dataset.fuseOrigBg : (td.style.backgroundColor || ""); '
        'if (td.dataset.fuseOrigBg === undefined) td.dataset.fuseOrigBg = rawBg; if (td.style.backgroundColor) td.style.removeProperty("background-color"); '
        'td.classList.remove("fuse-cell-exact", "fuse-cell-fuzzy", "fuse-cell-mismatch", "fuse-cell-neutral"); '
        "const m = rawBg.match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)/i); "
        "if (m) { const r = Number(m[1]), g = Number(m[2]), b = Number(m[3]); "
        'if (r >= 245 && g >= 245 && b >= 245) td.classList.add("fuse-cell-neutral"); '
        'else if (g > r + 20 && g > b + 15) td.classList.add("fuse-cell-exact"); '
        'else if (r > b + 35 && g > b + 20) td.classList.add("fuse-cell-fuzzy"); '
        'else if (r > g + 25) td.classList.add("fuse-cell-mismatch"); } '
        'else if (/^#(3c3|33cc33|22c55e)/i.test(rawBg.trim())) td.classList.add("fuse-cell-exact"); } }); '
        "} finally { isEnhancingDom = false; } } "
        "function applyColumnVisibility(visibleCols) { if (!Array.isArray(visibleCols)) return; window.FUSE_VISIBLE_COLUMNS = visibleCols; "
        'const visSet = new Set(visibleCols), ths = Array.from(document.querySelectorAll("#main-interface-table tr:nth-child(2) th")); '
        '(Array.isArray(window.FUSE_ALL_COLUMNS) ? window.FUSE_ALL_COLUMNS : []).forEach(col => { const show = visSet.has(col), safeCol = (typeof CSS !== "undefined" && typeof CSS.escape === "function") ? CSS.escape(col) : String(col).replace(/[^a-zA-Z0-9_-]/g, "\\\\$&"); '
        'document.querySelectorAll("#main-interface-table .col_" + safeCol).forEach(el => el.classList.toggle("fuse-col-hidden", !show)); '
        'ths.forEach(th => { if (th.textContent && th.textContent.trim() === col) th.classList.toggle("fuse-col-hidden", !show); }); }); } '
        'function notifyAvailableColumns() { if (window.parent && window.parent !== window) window.parent.postMessage({ type: "FUSE.columns", nonce: window.FUSE_NONCE, scores_visible: Boolean(window.FUSE_SCORES_VISIBLE), all_columns: window.FUSE_ALL_COLUMNS, visible_columns: window.FUSE_VISIBLE_COLUMNS }, FUSE_PARENT_ORIGIN); } '
        'function isSelfRow(row) { return !row || (rowUid(row, "l") === rowUid(row, "r") && rowSrc(row, "l") === rowSrc(row, "r")); } '
        'function rowPairKey(row) { return `${rowSrc(row, "l")}:${rowUid(row, "l")}:${rowSrc(row, "r")}:${rowUid(row, "r")}`; } '
        'function trUid(d) { if (!d) return ""; const v = d[FUSE_UID_COL] ?? d.unique_id ?? d.uid; return v !== undefined && v !== null ? String(v) : ""; } '
        'function trSrc(d) { if (!d) return ""; const v = d[FUSE_SRC_COL] ?? d.source_dataset ?? d.src; return v !== undefined && v !== null && String(v) !== "" ? String(v) : ""; } '
        'function hasSrcArgs(sL, sR) { return (sL !== undefined && sL !== null && String(sL) !== "") || (sR !== undefined && sR !== null && String(sR) !== ""); } '
        'function pairMatch(r, uL, uR, sL, sR, hasSrc) { if (!r || isSelfRow(r)) return false; const rl = rowUid(r, "l"), rr = rowUid(r, "r"), sl = rowSrc(r, "l"), sr = rowSrc(r, "r"), defOk = sL === "default" && sR === "default" && sl === sr; return (rl === uL && rr === uR && (!hasSrc || defOk || (sl === sL && sr === sR))) || (rl === uR && rr === uL && (!hasSrc || defOk || (sl === sR && sr === sL))); } '
        'function getFocal(rows) { const init = Array.isArray(window.pairwise_comparison_data_from_splink) ? window.pairwise_comparison_data_from_splink : [], sr = init.find(r => r && isSelfRow(r)) || rows.find(r => r && isSelfRow(r)); if (sr) return { uid: rowUid(sr, "l"), src: rowSrc(sr, "l") }; const r0 = rows.find(Boolean); if (r0 && r0.original_record_unique_id !== undefined && r0.original_record_unique_id !== null) { const fs = r0.original_record_source_dataset; return { uid: String(r0.original_record_unique_id), src: fs !== undefined && fs !== null && String(fs) !== "" ? String(fs) : "default" }; } return null; } '
        "function postFuseLabels(rows) { const allRows = Array.isArray(rows) ? rows : []; "
        "if (!hasSeededInitialOutput && rows === window.__fuse_output_data) { hasSeededInitialOutput = true; allRows.forEach(r => { if (r && !isSelfRow(r) && r.clerical_match_score !== undefined) emittedLabelScores.set(rowPairKey(r), r.clerical_match_score); }); setTimeout(() => { enhanceSltTable(); applyColumnVisibility(window.FUSE_VISIBLE_COLUMNS); notifyAvailableColumns(); }, 0); return; } "
        'if (window.parent && window.parent !== window) { const changed = allRows.filter(r => { if (!r || isSelfRow(r) || r.clerical_match_score === undefined) return false; const k = rowPairKey(r); if (emittedLabelScores.get(k) === r.clerical_match_score) return false; emittedLabelScores.set(k, r.clerical_match_score); return true; }).map(r => Object.assign({}, r, { unique_id_l: rowUid(r, "l"), unique_id_r: rowUid(r, "r"), source_dataset_l: rowSrc(r, "l"), source_dataset_r: rowSrc(r, "r") })); if (!changed.length) return; '
        'const sv = Boolean(window.FUSE_SCORES_VISIBLE); window.parent.postMessage({ type: "FUSE.labels", nonce: window.FUSE_NONCE, scores_visible: sv, rows: changed }, FUSE_PARENT_ORIGIN); } } '
        "window.postFuseLabels = postFuseLabels; "
        'window.dispatchFuseLabel = function(uid_l, uid_r, score, src_l, src_r) { hasSeededInitialOutput = true; const rows = Array.isArray(window.__fuse_output_data) ? window.__fuse_output_data.slice() : [], uL = String(uid_l ?? ""), uR = String(uid_r ?? ""), hasSrc = hasSrcArgs(src_l, src_r), sL = src_l ? String(src_l) : "default", sR = src_r ? String(src_r) : "default", idx = rows.findIndex(r => pairMatch(r, uL, uR, sL, sR, hasSrc)); let rowObj; '
        'if (idx >= 0) { emittedLabelScores.delete(rowPairKey(rows[idx])); rowObj = Object.assign({}, rows[idx], { clerical_match_score: score }); rows[idx] = rowObj; } else { rowObj = { unique_id_l: uid_l, unique_id_r: uid_r, source_dataset_l: sL, source_dataset_r: sR, clerical_match_score: score }; rowObj[FUSE_UID_COL + "_l"] = uid_l; rowObj[FUSE_UID_COL + "_r"] = uid_r; rowObj[FUSE_SRC_COL + "_l"] = sL; rowObj[FUSE_SRC_COL + "_r"] = sR; emittedLabelScores.delete(rowPairKey(rowObj)); rows.push(rowObj); } window.__fuse_output_data = rows; postFuseLabels([rowObj]); '
        'if (window.parent && window.parent !== window) window.parent.postMessage({ type: "label_decision", nonce: window.FUSE_NONCE, uid_l, uid_r, src_l: sL, src_r: sR, clerical_match_score: score, scores_visible: Boolean(window.FUSE_SCORES_VISIBLE) }, FUSE_PARENT_ORIGIN); }; '
        'window.addEventListener("DOMContentLoaded", () => { const tableEl = document.querySelector("#observablehq-table-interface"); if (tableEl) { tableEl.addEventListener("change", e => { if (e.isTrusted) { hasSeededInitialOutput = true; postFuseLabels(window.__fuse_output_data); } }); let rafId = 0; new MutationObserver(() => { if (isEnhancingDom || rafId) return; rafId = requestAnimationFrame(() => { rafId = 0; if (!isEnhancingDom) { enhanceSltTable(); applyColumnVisibility(window.FUSE_VISIBLE_COLUMNS); } }); }).observe(tableEl, { childList: true, subtree: true }); } enhanceSltTable(); applyColumnVisibility(window.FUSE_VISIBLE_COLUMNS); notifyAvailableColumns(); }); '
        'window.addEventListener("message", event => { if (event.source !== window.parent) return; const data = event.data; if (!data || data.nonce !== window.FUSE_NONCE) return; '
        'if (data.type === "FUSE.set_theme") { const l = data.theme === "light"; document.documentElement.classList.toggle("fuse-light", l); document.body.classList.toggle("fuse-light", l); return; } '
        'if (data.type === "FUSE.set_visible_columns" && Array.isArray(data.visible_columns)) { applyColumnVisibility(data.visible_columns); return; } '
        'if (data.type === "slt:set-scores-visible" || data.type === "toggle_scores" || data.type === "set_scores_visible") { const sv = FUSE_HOLDOUT_LOCKED ? false : (data.scores_visible !== undefined ? Boolean(data.scores_visible) : (data.visible !== undefined ? Boolean(data.visible) : !window.FUSE_SCORES_VISIBLE)); window.FUSE_SCORES_VISIBLE = window.SHOW_SPLINK_PREDICTIONS = sv; document.body.classList.toggle("scores-hidden", !sv); const b = document.getElementById("slt-blind-banner"); if (b) b.style.display = sv ? "none" : "block"; return; } '
        'if (data.type === "FUSE.decision" || data.type === "FUSE.select_pair") { const rows = Array.isArray(window.__fuse_output_data) ? window.__fuse_output_data.slice() : [], uidL = String(data.uid_l ?? ""), uidR = String(data.uid_r ?? ""), hasSrc = hasSrcArgs(data.src_l, data.src_r), sL = data.src_l ? String(data.src_l) : "default", sR = data.src_r ? String(data.src_r) : "default", matchFn = r => pairMatch(r, uidL, uidR, sL, sR, hasSrc), idx = rows.findIndex(matchFn), nonSelfIdx = rows.filter(r => !isSelfRow(r)).findIndex(matchFn), focal = getFocal(rows), srcChk = hasSrc && !(sL === "default" && sR === "default" && focal && focal.src !== "default"), lFocal = Boolean(focal && uidL === focal.uid && (!srcChk || sL === focal.src)), rFocal = Boolean(focal && uidR === focal.uid && (!srcChk || sR === focal.src)); '
        'let candUid = "", candSrc = ""; if (lFocal && !rFocal) { candUid = uidR; candSrc = srcChk ? sR : ""; } else if (rFocal && !lFocal) { candUid = uidL; candSrc = srcChk ? sL : ""; } else if (idx >= 0 && focal) { const mr = rows[idx], rNotF = rowUid(mr, "r") !== focal.uid || rowSrc(mr, "r") !== focal.src; candUid = rowUid(mr, rNotF ? "r" : "l"); candSrc = rowSrc(mr, rNotF ? "r" : "l"); } '
        'const pmTrs = Array.from(document.querySelectorAll("#observablehq-table-interface tr.potential_match_table_row")), allTrs = pmTrs.length ? pmTrs : Array.from(document.querySelectorAll("#observablehq-table-interface tbody tr:not(.original_record_row):not(.potential_matches_spacer_row)")), targetTr = (candUid !== "" ? allTrs.find(tr => { const d = tr.__data__, u = trUid(d), s = trSrc(d); return u === candUid && (!candSrc || !s || s === candSrc); }) : null) || (nonSelfIdx >= 0 ? allTrs[nonSelfIdx] : null); '
        'if (data.type === "FUSE.decision") { const score = data.clerical_match_score !== undefined ? data.clerical_match_score : (data.decision === "match" ? 1.0 : (data.decision === "non_match" ? 0.0 : null)); if (idx >= 0) { rows[idx] = Object.assign({}, rows[idx], { clerical_match_score: score }); window.__fuse_output_data = rows; emittedLabelScores.set(rowPairKey(rows[idx]), score); } if (targetTr && score !== null && score !== undefined) { const ctrl = targetTr.querySelector("form.__ns__, input, select"); if (ctrl) { ctrl.value = score; ctrl.dispatchEvent(new Event("input", { bubbles: true })); ctrl.dispatchEvent(new Event("change", { bubbles: true })); } } } '
        'if (targetTr && typeof targetTr.scrollIntoView === "function") targetTr.scrollIntoView({ block: "nearest" }); } }); '
        'const FUSE_HOTKEYS = new Set(["m", "y", "1", "n", "2", "u", "3", "b", "arrowright", "arrowleft", "backspace", "escape"]); '
        'window.addEventListener("keydown", e => { if (!e || e.defaultPrevented || e.repeat || e.altKey || e.shiftKey || !window.parent || window.parent === window) return; '
        'const rawKey = typeof e.key === "string" ? e.key : "", low = rawKey.toLowerCase(), isModZ = Boolean((e.ctrlKey || e.metaKey) && low === "z"); '
        "if ((e.ctrlKey || e.metaKey) && !isModZ) return; if (!isModZ && !FUSE_HOTKEYS.has(low)) return; "
        'const t = e.target, tag = t && typeof t.tagName === "string" ? t.tagName.toUpperCase() : ""; '
        'if ((tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || Boolean(t && t.isContentEditable)) && low !== "escape") return; '
        'if (typeof e.preventDefault === "function") e.preventDefault(); '
        'window.parent.postMessage({ type: "FUSE.hotkey", nonce: window.FUSE_NONCE, key: isModZ ? "mod+z" : rawKey }, FUSE_PARENT_ORIGIN); });'
    )


def _slt_body_header(n_attr: str, *, initial_vis: bool, holdout_locked: bool) -> str:
    b_cls = "" if initial_vis else ' class="scores-hidden"'
    b_disp = "none" if initial_vis else "block"
    b_txt = (
        "Blind Holdout Mode Locked — Model predictions hidden to prevent annotator bias"
        if holdout_locked
        else "Blind Review Mode Active — Model predictions hidden (press B or toggle Blind Mode to reveal)"
    )
    return f'<body{b_cls}>\n<div id="fuse-labelling-tool-root" data-fuse-nonce="{n_attr}" style="display:none"><h3>FUSE Labelling Tool</h3></div>\n<div id="slt-blind-banner" style="display:{b_disp}">{b_txt}</div>'


def _stamp_script_nonces(raw_html: str, n_attr: str) -> str:
    return re.sub(r"<script(?![^>]*\bnonce=)(?=\s|>)", f'<script nonce="{n_attr}"', raw_html, flags=re.I)


@functools.lru_cache(maxsize=8)
def _cached_slt_template_parts(lt_dir_str: str, mount_preds: bool) -> tuple[str, ...]:
    lt_dir = Path(lt_dir_str)
    jfh: Any = _c.json_for_html
    assets = {
        fn: p.read_text("utf-8") if (p := lt_dir / fn).is_file() else _c.read_splink_labelling_resource(fn)
        for fn in ("slt.js", "d3.js", "stdlib.js")
    }
    tpl_path = lt_dir / "template.html"
    tpl = (
        tpl_path.read_text(encoding="utf-8")
        if tpl_path.is_file()
        else _c.read_splink_labelling_resource("template.html")
    )
    tpl = tpl.replace('"@@{fuse_nonce}"', "@@{fuse_nonce_json}")
    tpl = _stamp_script_nonces(tpl, "@@{fuse_nonce}")
    tpl = tpl.replace(
        "<title>Splink Clerical Labelling Tool (FUSE Offline Bundle)</title>", "<title>FUSE Labelling Tool</title>"
    )
    tpl = tpl.replace("<body>", "@@{fuse_body_header}", 1).replace("</body>", "@@{fuse_body_tail}", 1)
    slt_js = assets["slt.js"]
    for old, new in _SLT_CUSTOM_UID_PATCHES:
        if old not in slt_js:
            raise RuntimeError(f"Unexpected slt.js format; missing patch anchor: {old[:80]!r}")
        slt_js = slt_js.replace(old, new, 1)
    static_td: dict[str, str] = {
        "slt": slt_js,
        "d3": assets["d3.js"],
        "stdlib": assets["stdlib.js"],
        **_c.labelling_template_fragments(view_in_jupyter=False, show_splink_predictions_in_interface=mount_preds),
        "show_predictions": str(jfh(mount_preds)),
    }
    rendered = re.sub(r"@@\{(\w+)\}", lambda m: static_td.get(m.group(1), m.group(0)), tpl)
    cleaned = re.sub(_GF2, "", re.sub(_GF1, "", rendered, flags=re.I), flags=re.I)
    return tuple(_SLT_SLOT_SPLIT_RE.split(cleaned))


def render_labelling_tool_html(
    comparisons_recs: list[_Rec],
    settings: _Rec,
    nonce: str,
    show_predictions: bool = False,
    *,
    hidden_columns: Iterable[str] = (),
    holdout_locked: bool = False,
    parent_origin: str = "http://tauri.localhost",
) -> str:
    jfh: Any = _c.json_for_html
    mc = _extract_model_columns(settings)
    recs, nset = _normalize_slt_inputs(comparisons_recs, settings, hidden_columns, model_cols=mc)
    uc = str(nset.get("unique_id_column_name") or "unique_id")
    sc = str(nset.get("source_dataset_column_name") or "source_dataset")
    if holdout_locked:
        recs = _strip_holdout_candidate_scores(recs, uc, sc)
    mc_low = {c.lower() for c in mc}
    sys_c, r0 = (uc, sc, "match_weight", "match_probability"), (recs[0] if recs else ())
    ac = [c for k in r0 if k.endswith("_l") and not k.startswith(_SKIP_PFX) and (c := k[:-2]) not in sys_c]
    vc = ([c for c in ac if c.lower() in mc_low] or list(ac)) if mc_low else list(ac)
    n_attr, n_json = html.escape(str(nonce), quote=True), str(jfh(str(nonce)))
    s_orig = (parent_origin or "").strip()
    eff_origin = s_orig if s_orig and s_orig != "*" else "http://tauri.localhost"
    lt_dir = _pkg_attr("resolve_resources_dir", resolve_resources_dir)() / "labelling_tool"
    mount_preds = not holdout_locked
    initial_vis = bool(show_predictions) and not holdout_locked
    parts = _pkg_attr("_cached_slt_template_parts", _cached_slt_template_parts)(str(lt_dir), mount_preds)
    hdr = _slt_body_header(n_attr, initial_vis=initial_vis, holdout_locked=holdout_locked)
    bridge = _slt_bridge_js(
        n_json,
        str(jfh(ac)),
        str(jfh(vc)),
        str(jfh(uc)),
        str(jfh(sc)),
        str(jfh(eff_origin)),
        initial_scores_visible=initial_vis,
        holdout_locked=holdout_locked,
    )
    tail = f'{_FUSE_SLT_CSS}<script nonce="{n_attr}">\n{bridge}\n</script></body>'
    slots = {
        "pairwise_comparison_data": str(jfh(recs, cls=_c.EverythingEncoder)),
        "splink_settings_data": str(jfh(nset, cls=_c.EverythingEncoder)),
        "fuse_nonce": n_attr,
        "fuse_nonce_json": n_json,
        "fuse_body_header": hdr,
        "fuse_body_tail": tail,
    }
    return "".join(slots[p] if idx % 2 else p for idx, p in enumerate(parts))
