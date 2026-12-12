"""Single quarantine seam for all `splink.internals` imports and private Linker adapters."""

from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.resources
import logging
import math
import threading
import uuid
import weakref
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import splink
import splink.blocking_analysis as ba
import splink.blocking_rule_library as brl
import splink.clustering as splink_clustering
import splink.comparison_level_library as cll
import splink.comparison_library as cl
import splink.exploratory as splink_exploratory
import splink.internals.accuracy as _acc
import splink.internals.charts as _charts
import splink.internals.exceptions as _exc
import splink.internals.html_utils as _html
import splink.internals.labelling_tool as _slt
import splink.internals.misc as _misc
import splink.internals.vertically_concatenate as _vc
from splink.internals.block_from_labels import block_from_labels as block_from_labels
from splink.internals.blocking_rule_creator import BlockingRuleCreator as BlockingRuleCreator
from splink.internals.comparison_creator import ComparisonCreator as ComparisonCreator
from splink.internals.comparison_level_creator import ComparisonLevelCreator as ComparisonLevelCreator
from splink.internals.one_to_one_clustering import one_to_one_clustering as one_to_one_clustering
from splink.internals.pipeline import CTEPipeline as CTEPipeline
from splink.internals.splink_dataframe import SplinkDataFrame as SplinkDataFrame

if TYPE_CHECKING:
    import duckdb

AccuracyChart, PrecisionRecallChart = _charts.AccuracyChart, _charts.PrecisionRecallChart
CumulativeBlockingRuleComparisonsGeneratedChart = _charts.CumulativeBlockingRuleComparisonsGeneratedChart
ROCChart, ThresholdSelectionToolChart = _charts.ROCChart, _charts.ThresholdSelectionToolChart
EMTrainingException, SplinkException = _exc.EMTrainingException, _exc.SplinkException
EverythingEncoder, json_for_html = _misc.EverythingEncoder, _html.json_for_html
truth_space_sqls = _acc.truth_space_table_from_labels_with_predictions_sqls
predictions_from_sample_of_pairwise_labels_sql: Any = _acc.predictions_from_sample_of_pairwise_labels_sql
select_found_by_blocking_rules: Any = _acc._select_found_by_blocking_rules
enqueue_df_concat_with_tf = _vc.enqueue_df_concat_with_tf
SPLINK_BLOCKING_ANALYSIS_LOCK = threading.RLock()
_ID_LIKE_NAMES = frozenset({"unique_id", "id", "uid", "rec_id", "record_id", "pk"})
_ID_LIKE_SUFFIXES = ("_id", "_uid", "_key", "_pk")


def _finite_float(val: Any) -> float | None:
    if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(f := float(val)):
        return f
    return None


def get_settings_obj(linker: Any) -> Any:
    """Return the internal Splink settings object on `linker`, or `None` if absent."""
    return getattr(linker, "_settings_obj", None)


def linker_settings_dict(linker: Any) -> dict[str, Any]:
    """Export `linker` settings as a dictionary via public `linker.misc.save_model_to_json()` with stub fallback."""
    if callable(fn := getattr(getattr(linker, "misc", None), "save_model_to_json", None)) and isinstance(
        d := fn(), Mapping
    ):
        return dict(d)
    so = get_settings_obj(linker)
    return dict(so.as_dict()) if callable(getattr(so, "as_dict", None)) else {}


def linker_link_type(linker: Any, default: str | None = None) -> str | None:
    """Return `link_type` configured on `linker`."""
    if isinstance(lt := linker_settings_dict(linker).get("link_type"), str) and lt:
        return lt
    raw = getattr(get_settings_obj(linker), "_link_type", None)
    return raw if isinstance(raw, str) and raw else default


def linker_has_comparisons(linker: Any) -> bool:
    """Return False only when `linker` explicitly has zero comparisons (`comparisons == []`)."""
    comps = getattr(get_settings_obj(linker), "comparisons", None)
    if isinstance(comps, (list, tuple)):
        return len(comps) > 0
    if comps is None and isinstance(dc := linker_settings_dict(linker).get("comparisons"), (list, tuple)):
        return len(dc) > 0
    return True


def linker_prior_mw_mp(linker: Any) -> tuple[float, float]:
    """Return `(match_weight, match_probability)` from `linker`'s prior `p` (`mw = log2(p / (1 - p))`, `mp = p`)."""
    so = get_settings_obj(linker)
    cms = getattr(so, "core_model_settings", None)
    raw = linker_settings_dict(linker).get("probability_two_random_records_match")
    if raw is None:
        raw = getattr(
            cms, "probability_two_random_records_match", getattr(so, "_probability_two_random_records_match", None)
        )
    f = _finite_float(raw)
    p = max(1e-9, min(1.0 - 1e-9, f)) if f is not None else 0.0001
    return math.log2(p / (1.0 - p)), p


def _copy_tf_cache_entries(src_linker: Any, dst_linker: Any) -> None:
    src_c = getattr(src_linker, "_intermediate_table_cache", None)
    reg_fn = getattr(getattr(dst_linker, "table_management", None), "register_term_frequency_lookup", None)
    if not isinstance(src_c, Mapping) or src_linker is dst_linker or not callable(reg_fn):
        return
    tf_by_key = {c.replace(" ", "_"): c for c in linker_tf_column_names(src_linker)}
    for k, v in src_c.items():
        ks = str(k)
        if ks.startswith("__splink__df_tf_") and isinstance(v, SplinkDataFrame):
            suffix = ks.removeprefix("__splink__df_tf_")
            reg_fn(v, tf_by_key.get(suffix, suffix))


def clone_linker_with_settings(linker: Any, **overrides: Any) -> Any:
    """Return `linker` if `overrides` already match, else reconstruct a `Linker` sharing `sdfs` and TF lookups."""
    if not isinstance(linker, splink.Linker):
        return linker
    clean = {k: v for k, v in linker_settings_dict(linker).items() if not str(k).startswith("__fuse_")}
    if all(clean.get(k) == v for k, v in overrides.items()):
        return linker
    sdfs = list((getattr(linker, "_input_tables_dict", None) or {}).values())
    if not sdfs:
        return linker
    sc = splink.SettingsCreator.from_path_or_dict({**clean, **overrides})
    cloned = splink.Linker(
        sdfs[0] if len(sdfs) == 1 else sdfs, settings=sc, log_level=logging.WARNING, validate_settings=False
    )
    _copy_tf_cache_entries(linker, cloned)
    return cloned


def _clamp_level_dict(lv: Mapping[str, Any]) -> dict[str, Any]:
    ld = dict(lv)
    if not ld.get("is_null_level"):
        for k in ("m_probability", "u_probability"):
            if (f := _finite_float(ld.get(k))) is not None:
                ld[k] = max(1e-6, min(1.0 - 1e-6, f))
    return ld


def _clamped_comparisons_json(comps: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for cmp in comps:
        if not isinstance(cmp, Mapping):
            continue
        cd = dict(cmp)
        if isinstance(lvls := cd.get("comparison_levels"), list):
            cd["comparison_levels"] = [_clamp_level_dict(lv) for lv in lvls if isinstance(lv, Mapping)]
        out.append(cd)
    return out


def sync_trained_linker_params(src_linker: Any, dst_linker: Any) -> Any:
    """Return `dst_linker` reconstructed with trained prior and clamped `m`/`u` level probabilities from `src_linker`."""
    if src_linker is dst_linker:
        return dst_linker
    src_d = linker_settings_dict(src_linker)
    overrides: dict[str, Any] = {}
    if (p := _finite_float(src_d.get("probability_two_random_records_match"))) is not None:
        overrides["probability_two_random_records_match"] = max(1e-9, min(1.0 - 1e-9, p))
    if isinstance(comps := src_d.get("comparisons"), list):
        overrides["comparisons"] = _clamped_comparisons_json(comps)
    return clone_linker_with_settings(dst_linker, **overrides) if overrides else dst_linker


def blocked_label_projection_cols(linker: Any) -> list[str]:
    """Return explicit ID, source, clerical_match_score, and match_key columns produced by `block_from_labels`."""
    cis = getattr(get_settings_obj(linker), "column_info_settings", None)
    uid_col = str(getattr(cis, "unique_id_column_name", None) or linker_uid_and_src_cols(linker, default_src=None)[0])
    src_col = getattr(cis, "source_dataset_column_name", None)
    cols = [f"{uid_col}_l", f"{uid_col}_r"]
    if isinstance(src_col, str) and src_col:
        cols.extend((f"{src_col}_l", f"{src_col}_r"))
    cols.extend(("clerical_match_score", "match_key"))
    return cols


def linker_uid_and_src_cols(linker: Any, *, default_src: str | None = "source_dataset") -> tuple[str, str | None]:
    """Extract `(unique_id_column_name, source_dataset_column_name)` from `linker`'s settings object."""
    so = get_settings_obj(linker)
    cis = getattr(so, "column_info_settings", None)
    uc_cands = (
        getattr(cis, "unique_id_column_name", None),
        getattr(so, "unique_id_column_name", None),
        getattr(so, "_unique_id_column_name", None),
    )
    sc_cands = (
        getattr(cis, "source_dataset_column_name", None),
        getattr(cis, "_source_dataset_column_name", None),
        getattr(so, "source_dataset_column_name", None),
    )
    uc = next((c for c in uc_cands if isinstance(c, str) and c), "unique_id")
    sc = next((c for c in sc_cands if isinstance(c, str) and c), default_src)
    return uc, sc


def is_id_like_col(col: str, *, allow_row: bool = False) -> bool:
    """Return True when `col` looks like a primary/unique identifier column name."""
    lo = col.lower()
    return (allow_row and lo == "__row") or lo in _ID_LIKE_NAMES or lo.endswith(_ID_LIKE_SUFFIXES)


def linker_tf_column_names(linker: Any) -> list[str]:
    cols = getattr(get_settings_obj(linker), "_term_frequency_columns", None) or ()
    out: list[str] = []
    for c in cols:
        unq = c.unquote().name if callable(getattr(c, "unquote", None)) else getattr(c, "name", None)
        if isinstance(unq, str) and (clean := unq.strip().strip('"')):
            out.append(clean)
    return out


def register_linker_tf_lookup(linker: Any, con: duckdb.DuckDBPyConnection, tbl_or_rel: Any, col_name: str) -> Any:
    raw_con = getattr(con, "_raw", con)
    rel = raw_con.table(tbl_or_rel) if isinstance(tbl_or_rel, str) else tbl_or_rel
    tf_sdf = linker._db_api.register(rel, table_name=f"__splink__tf_{uuid.uuid4().hex[:8]}")
    return linker.table_management.register_term_frequency_lookup(tf_sdf, col_name)


def splink_version() -> str:
    with contextlib.suppress(importlib.metadata.PackageNotFoundError):
        return importlib.metadata.version("splink")
    return str(getattr(splink, "__version__", "unknown"))


def verify_splink_compat() -> dict[str, Any]:
    gk = (
        "BlockingRuleCreator ComparisonCreator ComparisonLevelCreator "
        "CumulativeBlockingRuleComparisonsGeneratedChart "
        "SplinkDataFrame CTEPipeline EverythingEncoder one_to_one_clustering "
        "truth_space_sqls predictions_from_sample_of_pairwise_labels_sql "
        "block_from_labels select_found_by_blocking_rules enqueue_df_concat_with_tf"
    )
    req: dict[str, Any] = {k: globals().get(k) for k in gk.split()}
    mods = (
        ("splink", splink, "DuckDBAPI Linker SettingsCreator ColumnExpression"),
        ("splink.blocking_rule_library", brl, "CustomRule block_on"),
        ("splink.comparison_library", cl, "CustomComparison"),
        ("splink.comparison_level_library", cll, "CustomLevel"),
        (
            "splink.blocking_analysis",
            ba,
            "count_comparisons_from_blocking_rules chart_comparisons_from_blocking_rules n_largest_blocks",
        ),
        ("splink.clustering", splink_clustering, "cluster_pairwise_predictions_at_threshold"),
        ("splink.exploratory", splink_exploratory, "completeness_chart profile_columns"),
    )
    for p, m, ks in mods:
        req.update({f"{p}.{a}": getattr(m, a, None) for a in ks.split()})
    if missing := [k for k, v in req.items() if v is None]:
        raise RuntimeError(f"Splink {splink_version()} missing symbols: {', '.join(missing)}")
    return {"compatible": True, "splink_version": splink_version(), "checked_symbols": sorted(req)}


def labelling_template_fragments(
    *, view_in_jupyter: bool = False, show_splink_predictions_in_interface: bool = False
) -> dict[str, str]:
    p, lid = "show_splink_predictions_in_interface", "labels_in_textarea"
    pc = f'<div id="observablehq-{p}"></div>' if show_splink_predictions_in_interface else ""
    lt = f'<div id="observablehq-{lid}"></div>' if view_in_jupyter else ""
    pi = f'if (name === "viewof {p}") return new slt.Inspector(document.querySelector("#observablehq-{p}"));'
    li = f'if (name === "{lid}") return new slt.Inspector(document.querySelector("#observablehq-{lid}"));'
    ks = ("prediction_control", "labels_textarea", "prediction_inspector", "labels_inspector")
    return dict(zip(ks, (pc, lt, pi if pc else "", li if lt else ""), strict=True))


def read_splink_labelling_resource(asset_name: str) -> str:
    lt_p, js_p = "internals/files/labelling_tool", "internals/files/external_js"
    am = {
        "slt.js": f"{lt_p}/slt.js",
        "template.html": f"{lt_p}/template.html",
        "d3.js": f"{js_p}/d3@7.8.5",
        "stdlib.js": f"{js_p}/stdlib.js@5.8.3",
    }
    rel, pfx = am.get(asset_name, asset_name), ("d3@" if asset_name == "d3.js" else "stdlib.js@")
    try:
        if not callable(fn := getattr(_slt, "read_resource", None)):
            raise FileNotFoundError(rel)
        return str(fn(rel))
    except Exception:
        with contextlib.suppress(Exception):
            for e in importlib.resources.files("splink").joinpath(js_p).iterdir():
                if asset_name in ("d3.js", "stdlib.js") and e.name.startswith(pfx) and e.is_file():
                    return e.read_text(encoding="utf-8")
        raise


def safe_level_probabilities(lvl: Any, *, raw: bool = False) -> tuple[float | None, float | None]:
    def _p(v: Any) -> float | None:
        return float(v) if isinstance(v, (int, float)) and not math.isnan(v) else None

    if lvl.get("is_null_level") if isinstance(lvl, dict) else getattr(lvl, "is_null_level", False):
        return None, None
    if isinstance(lvl, dict):
        return _p(lvl.get("m_probability")), _p(lvl.get("u_probability"))
    pfx, out = ("_" if raw else ""), list[float | None]([None, None])
    for i, a in enumerate((f"{pfx}m_probability", f"{pfx}u_probability")):
        with contextlib.suppress(ValueError, AttributeError):
            out[i] = _p(getattr(lvl, a, None))
    return out[0], out[1]


def _finite_prob_list(recs: Any) -> list[float]:
    if not isinstance(recs, list | tuple):
        return []
    return [f for rec in recs if isinstance(rec, Mapping) and (f := _finite_float(rec.get("probability"))) is not None]


def _collect_level_snapshots(
    lv: Any, cname: str, idx: int, samples: dict[tuple[str, int, str], list[float]], eps: float
) -> bool:
    for tag, attr in (("m", "_trained_m_probabilities"), ("u", "_trained_u_probabilities")):
        if vals := _finite_prob_list(getattr(lv, attr, None)):
            samples.setdefault((cname, idx, tag), []).extend(vals)
    raw_m, raw_u = safe_level_probabilities(lv, raw=True)
    return (raw_m is not None and raw_m < eps) or (raw_u is not None and raw_u < eps)


_CARRIED_EM_SAMPLES: weakref.WeakKeyDictionary[Any, dict[tuple[str, int, str], list[float]]] = (
    weakref.WeakKeyDictionary()
)


def get_carried_em_samples(linker: Any) -> dict[tuple[str, int, str], list[float]]:
    """Return carried pre-clone EM probability samples for `linker` without mutating Splink internals."""
    try:
        raw = _CARRIED_EM_SAMPLES.get(linker)
    except TypeError:
        return {}
    return {k: list(vs) for k, vs in raw.items()} if raw else {}


def set_carried_em_samples(linker: Any, samples: Mapping[tuple[str, int, str], list[float]]) -> None:
    """Attach (or clear when empty) carried pre-clone EM probability samples disjoint from native snapshots."""
    with contextlib.suppress(TypeError):
        if not samples:
            _CARRIED_EM_SAMPLES.pop(linker, None)
        else:
            _CARRIED_EM_SAMPLES[linker] = {k: list(vs) for k, vs in samples.items()}


def trained_prob_snapshots(linker: Any, eps: float = 1e-6) -> tuple[dict[tuple[str, int, str], list[float]], set[str]]:
    """Collect per-level trained m/u numeric samples and comparisons with any raw sub-`eps` trained probability."""
    samples: dict[tuple[str, int, str], list[float]] = {}
    subfloor_comps: set[str] = set()
    for cc in getattr(get_settings_obj(linker), "comparisons", None) or ():
        if cname := str(getattr(cc, "output_column_name", None) or ""):
            for idx, lv in enumerate(getattr(cc, "_comparison_levels_excluding_null", None) or ()):
                if _collect_level_snapshots(lv, cname, idx, samples, eps):
                    subfloor_comps.add(cname)
    return samples, subfloor_comps


def get_linker_duckdb_con(linker: Any) -> duckdb.DuckDBPyConnection | None:
    api, ks = getattr(linker, "_db_api", None), ("duckdb_con", "_con", "con", "_connection")
    con = next((v for a in ks if (v := getattr(api, a, None)) is not None), None)
    return cast("duckdb.DuckDBPyConnection | None", con)


def drop_sdfs(*sdfs: Any, force: bool = False, evict_linker: Any = None) -> None:
    reg = getattr(getattr(evict_linker, "_db_api", None), "_registered_table_names", None)
    for s in sdfs:
        if s is not None:
            with contextlib.suppress(Exception):
                s.drop_table_from_database_and_remove_from_cache(force_non_splink_table=force)
            if isinstance(reg, set):
                reg -= {getattr(s, "templated_name", None), getattr(s, "physical_name", None)}
    cache = getattr(evict_linker, "_intermediate_table_cache", None)
    if isinstance(cache, Mapping) and (bp := cache.get("__splink__blocked_id_pairs")) is not None:
        with contextlib.suppress(Exception):
            bp.drop_table_from_database_and_remove_from_cache()


def splink_table_names(owner: Any) -> set[str]:
    """Tables a Splink db_api (or linker) made: tracked creations plus its auto-registered `__splink__*` inputs."""
    api = getattr(owner, "_db_api", owner)
    return set(getattr(api, "_created_tables", ())) | {
        n for n in getattr(api, "_registered_table_names", ()) if str(n).startswith("__splink__")
    }


def drop_created_tables(con: Any, owner: Any, keep: set[str] | frozenset[str] = frozenset()) -> None:
    """Drop only what this db_api created since `keep` was snapshotted; never sweep `__splink__%` on the shared DB.

    Splink also makes untracked siblings (`__splink__bridges_<h>`) that share the hash suffix of a tracked table.
    """
    raw = getattr(con, "_raw", con)
    api = getattr(owner, "_db_api", owner)
    made = splink_table_names(api) - keep
    sfx = {n.rsplit("_", 1)[-1] for n in set(getattr(api, "_created_tables", ())) - keep}
    with contextlib.suppress(Exception):
        made |= {
            t
            for (t,) in raw.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_name LIKE '\\_\\_splink\\_\\_%' ESCAPE '\\'"
            ).fetchall()
            if t.rsplit("_", 1)[-1] in sfx
        }
    for n in made:
        for kind in ("TABLE", "VIEW"):
            with contextlib.suppress(Exception):
                raw.execute(f'DROP {kind} IF EXISTS "{str(n).replace(chr(34), chr(34) * 2)}"')
    if isinstance(cache := getattr(owner, "_intermediate_table_cache", None), Mapping):
        for v in [v for v in cache.values() if getattr(v, "physical_name", None) in made]:
            with contextlib.suppress(Exception):
                api.remove_splinkdataframe_from_cache(v)
    for s_attr in ("_created_tables", "_registered_table_names"):
        if isinstance(reg := getattr(api, s_attr, None), set):
            reg -= made
