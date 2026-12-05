"""Single quarantine seam for all `splink.internals` imports and private Linker adapters."""

from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.resources
import logging
import math
import threading
import uuid
from collections.abc import Mapping, MutableMapping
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
    if callable(fn := getattr(getattr(linker, "misc", None), "save_model_to_json", None)) and isinstance(d := fn(), Mapping):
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
        raw = getattr(cms, "probability_two_random_records_match", getattr(so, "_probability_two_random_records_match", None))
    f = _finite_float(raw)
    p = max(1e-9, min(1.0 - 1e-9, f)) if f is not None else 0.0001
    return math.log2(p / (1.0 - p)), p


def clamp_linker_prior(linker: Any) -> None:
    """Clamp `probability_two_random_records_match` into `[1e-9, 1 - 1e-9]` without writing to `_settings_obj`."""
    so = get_settings_obj(linker)
    cms = getattr(so, "core_model_settings", None)
    if cms is not None:
        if (f := _finite_float(getattr(cms, "probability_two_random_records_match", None))) is not None:
            cms.probability_two_random_records_match = max(1e-9, min(1.0 - 1e-9, f))
        return
    if isinstance(ns := getattr(so, "__dict__", None), dict) and (f := _finite_float(ns.get("_probability_two_random_records_match"))) is not None:
        ns["_probability_two_random_records_match"] = max(1e-9, min(1.0 - 1e-9, f))


def _copy_level_trained_history(src_so: Any, dst_so: Any) -> None:
    for scmp, dcmp in zip(getattr(src_so, "comparisons", ()) or (), getattr(dst_so, "comparisons", ()) or (), strict=False):
        for slv, dlv in zip(getattr(scmp, "comparison_levels", ()) or (), getattr(dcmp, "comparison_levels", ()) or (), strict=False):
            for attr in ("_trained_m_probabilities", "_trained_u_probabilities"):
                if isinstance(vals := getattr(slv, attr, None), list) and vals:
                    setattr(dlv, attr, list(vals))


def _copy_tf_cache_entries(src_linker: Any, dst_linker: Any) -> None:
    src_c = getattr(src_linker, "_intermediate_table_cache", None)
    dst_c = getattr(dst_linker, "_intermediate_table_cache", None)
    if isinstance(src_c, MutableMapping) and isinstance(dst_c, MutableMapping) and src_c is not dst_c:
        for k, v in src_c.items():
            if str(k).startswith("__splink__df_tf_"):
                dst_c[k] = v


def clone_linker_with_settings(linker: Any, **overrides: Any) -> Any:
    """Return `linker` if `overrides` already match, else reconstruct a `Linker` sharing `sdfs`, TF lookups, and EM history."""
    if not isinstance(linker, splink.Linker):
        return linker
    clean = {k: v for k, v in linker_settings_dict(linker).items() if not str(k).startswith("__fuse_")}
    if all(clean.get(k) == v for k, v in overrides.items()):
        return linker
    sdfs = list((getattr(linker, "_input_tables_dict", None) or {}).values())
    if not sdfs:
        return linker
    sc = splink.SettingsCreator.from_path_or_dict({**clean, **overrides})
    cloned = splink.Linker(sdfs[0] if len(sdfs) == 1 else sdfs, settings=sc, log_level=logging.WARNING, validate_settings=False)
    _copy_tf_cache_entries(linker, cloned)
    _copy_level_trained_history(get_settings_obj(linker), get_settings_obj(cloned))
    return cloned


def _sync_level_probs(slv: Any, dlv: Any) -> None:
    if getattr(dlv, "is_null_level", False):
        return
    sm, su_p = safe_level_probabilities(slv)
    if sm is not None:
        set_level_probability(dlv, "m", max(1e-6, min(1.0 - 1e-6, sm)))
    if su_p is not None:
        set_level_probability(dlv, "u", max(1e-6, min(1.0 - 1e-6, su_p)))


def sync_trained_linker_params(src_linker: Any, dst_linker: Any) -> None:
    """Copy trained prior, `m`/`u` level probabilities, trained history lists, and EM sessions from `src_linker` to `dst_linker`."""
    if src_linker is dst_linker:
        return
    src_so, dst_so = get_settings_obj(src_linker), get_settings_obj(dst_linker)
    src_cms, dst_cms = getattr(src_so, "core_model_settings", None), getattr(dst_so, "core_model_settings", None)
    if src_cms is not None and dst_cms is not None:
        dst_cms.probability_two_random_records_match = src_cms.probability_two_random_records_match
    for scmp, dcmp in zip(getattr(src_so, "comparisons", ()) or (), getattr(dst_so, "comparisons", ()) or (), strict=False):
        for slv, dlv in zip(getattr(scmp, "comparison_levels", ()) or (), getattr(dcmp, "comparison_levels", ()) or (), strict=False):
            _sync_level_probs(slv, dlv)
    _copy_level_trained_history(src_so, dst_so)
    src_sess = getattr(src_linker, "_em_training_sessions", None)
    dst_sess = getattr(dst_linker, "_em_training_sessions", None)
    if isinstance(src_sess, list) and isinstance(dst_sess, list):
        dst_sess.extend(s for s in src_sess if s not in dst_sess)


def linker_uid_and_src_cols(linker: Any, *, default_src: str | None = "source_dataset") -> tuple[str, str | None]:
    """Extract `(unique_id_column_name, source_dataset_column_name)` from `linker`'s settings object."""
    so = get_settings_obj(linker)
    cis = getattr(so, "column_info_settings", None)
    uc_cands = (getattr(cis, "unique_id_column_name", None), getattr(so, "unique_id_column_name", None), getattr(so, "_unique_id_column_name", None))
    sc_cands = (getattr(cis, "source_dataset_column_name", None), getattr(cis, "_source_dataset_column_name", None), getattr(so, "source_dataset_column_name", None))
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
        ("splink.blocking_analysis", ba, "count_comparisons_from_blocking_rules chart_comparisons_from_blocking_rules n_largest_blocks"),
        ("splink.clustering", splink_clustering, "cluster_pairwise_predictions_at_threshold"),
        ("splink.exploratory", splink_exploratory, "completeness_chart profile_columns"),
    )
    for p, m, ks in mods:
        req.update({f"{p}.{a}": getattr(m, a, None) for a in ks.split()})
    if missing := [k for k, v in req.items() if v is None]:
        raise RuntimeError(f"Splink {splink_version()} missing symbols: {', '.join(missing)}")
    return {"compatible": True, "splink_version": splink_version(), "checked_symbols": sorted(req)}


def labelling_template_fragments(*, view_in_jupyter: bool = False, show_splink_predictions_in_interface: bool = False) -> dict[str, str]:
    p, lid = "show_splink_predictions_in_interface", "labels_in_textarea"
    pc = f'<div id="observablehq-{p}"></div>' if show_splink_predictions_in_interface else ""
    lt = f'<div id="observablehq-{lid}"></div>' if view_in_jupyter else ""
    pi = f'if (name === "viewof {p}") return new slt.Inspector(document.querySelector("#observablehq-{p}"));'
    li = f'if (name === "{lid}") return new slt.Inspector(document.querySelector("#observablehq-{lid}"));'
    ks = ("prediction_control", "labels_textarea", "prediction_inspector", "labels_inspector")
    return dict(zip(ks, (pc, lt, pi if pc else "", li if lt else ""), strict=True))


def read_splink_labelling_resource(asset_name: str) -> str:
    lt_p, js_p = "internals/files/labelling_tool", "internals/files/external_js"
    am = {"slt.js": f"{lt_p}/slt.js", "template.html": f"{lt_p}/template.html", "d3.js": f"{js_p}/d3@7.8.5", "stdlib.js": f"{js_p}/stdlib.js@5.8.3"}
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


def set_level_probability(lvl: Any, kind: str, value: float) -> None:
    attr = f"{kind}_probability"
    setattr(lvl, attr, value)
    if not isinstance(getattr(type(lvl), attr, None), property):
        setattr(lvl, f"_{attr}", value)
    if isinstance(d := getattr(lvl, "_comparison_level_dict", None), dict):
        d[attr] = value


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
    if cache is not None and "__splink__blocked_id_pairs" in cache:
        with contextlib.suppress(Exception):
            del cache["__splink__blocked_id_pairs"]


def splink_table_names(owner: Any) -> set[str]:
    """Tables a Splink db_api (or linker) made: tracked creations plus its auto-registered `__splink__*` inputs."""
    api = getattr(owner, "_db_api", owner)
    return set(getattr(api, "_created_tables", ())) | {n for n in getattr(api, "_registered_table_names", ()) if str(n).startswith("__splink__")}


def drop_created_tables(con: Any, owner: Any, keep: set[str] | frozenset[str] = frozenset()) -> None:
    """Drop only what this db_api created since `keep` was snapshotted; never sweep `__splink__%` on the shared DB.

    Splink also makes untracked siblings (`__splink__bridges_<h>`) that share the hash suffix of a tracked table.
    """
    raw = getattr(con, "_raw", con)
    api = getattr(owner, "_db_api", owner)
    made = splink_table_names(api) - keep
    sfx = {n.rsplit("_", 1)[-1] for n in set(getattr(api, "_created_tables", ())) - keep}
    with contextlib.suppress(Exception):
        made |= {t for (t,) in raw.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '\\_\\_splink\\_\\_%' ESCAPE '\\'").fetchall() if t.rsplit("_", 1)[-1] in sfx}
    for n in made:
        for kind in ("TABLE", "VIEW"):
            with contextlib.suppress(Exception):
                raw.execute(f'DROP {kind} IF EXISTS "{str(n).replace(chr(34), chr(34) * 2)}"')
    if isinstance(cache := getattr(owner, "_intermediate_table_cache", None), MutableMapping):
        for k in [k for k, v in cache.items() if getattr(v, "physical_name", None) in made]:
            with contextlib.suppress(Exception):
                del cache[k]
    for s_attr in ("_created_tables", "_registered_table_names"):
        if isinstance(reg := getattr(api, s_attr, None), set):
            reg -= made
