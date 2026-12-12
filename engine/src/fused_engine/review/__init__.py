"""Active-learning review queue sampler (P-17), 4-band holdout sampler, and calibration utilities."""

from __future__ import annotations

from fused_engine.sqlutil import clamp_prob, sigmoid

from .calibration import _beta_nll as _beta_nll
from .calibration import _binom_cdf_le as _binom_cdf_le
from .calibration import _fit_l2_logistic as _fit_l2_logistic
from .calibration import _logistic_grad_hess as _logistic_grad_hess
from .calibration import _solve_linear_system as _solve_linear_system
from .calibration import apply_beta_calibration as apply_beta_calibration
from .calibration import certify_ltt_3zone_thresholds as certify_ltt_3zone_thresholds
from .calibration import detect_noisy_labels_confident_learning as detect_noisy_labels_confident_learning
from .calibration import fit_asymmetric_beta_calibration as fit_asymmetric_beta_calibration
from .calibration import fit_noise_aware_beta_calibration as fit_noise_aware_beta_calibration
from .holdout import HOLDOUT_PAIR_SEP as HOLDOUT_PAIR_SEP
from .holdout import _band0_rel_sql as _band0_rel_sql
from .holdout import _holdout_endpoint_exprs as _holdout_endpoint_exprs
from .holdout import _holdout_norm_rel_sql as _holdout_norm_rel_sql
from .holdout import _infer_holdout_multi_source as _infer_holdout_multi_source
from .holdout import _sample_band0_count_and_rows as _sample_band0_count_and_rows
from .holdout import canonical_holdout_pair_key as canonical_holdout_pair_key
from .holdout import materialize_holdout_candidates as materialize_holdout_candidates
from .holdout import sample_holdout_bands as sample_holdout_bands
from .oasis import compute_oasis_f1_propensities as compute_oasis_f1_propensities
from .oasis import compute_oasis_f1_propensities_duckdb as compute_oasis_f1_propensities_duckdb
from .oasis import estimate_active_inference_metrics as estimate_active_inference_metrics
from .oasis import estimate_active_inference_metrics_chunked as estimate_active_inference_metrics_chunked
from .oasis import estimate_active_inference_metrics_duckdb as estimate_active_inference_metrics_duckdb
from .oasis import update_oasis_f1_propensities as update_oasis_f1_propensities
from .sampling import _source_meta as _source_meta
from .sampling import apportion_batch_quotas as apportion_batch_quotas
from .sampling import materialize_round_candidates as materialize_round_candidates
from .sampling import sample_review_batch_cte as sample_review_batch_cte

_clip_prob = clamp_prob
_sigmoid = sigmoid

__all__ = [
    "HOLDOUT_PAIR_SEP",
    "apply_beta_calibration",
    "apportion_batch_quotas",
    "canonical_holdout_pair_key",
    "certify_ltt_3zone_thresholds",
    "compute_oasis_f1_propensities",
    "compute_oasis_f1_propensities_duckdb",
    "detect_noisy_labels_confident_learning",
    "estimate_active_inference_metrics",
    "estimate_active_inference_metrics_chunked",
    "estimate_active_inference_metrics_duckdb",
    "fit_asymmetric_beta_calibration",
    "fit_noise_aware_beta_calibration",
    "materialize_holdout_candidates",
    "materialize_round_candidates",
    "sample_holdout_bands",
    "sample_review_batch_cte",
    "update_oasis_f1_propensities",
]
