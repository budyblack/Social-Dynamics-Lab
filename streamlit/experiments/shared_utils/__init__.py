"""Shared utilities for all experiments.

This module contains common configuration and helper functions used
across different experiment types.
"""

from .param_config import PARAM_RANGES, INTEGER_PARAMS
from .stub_and_malicious import (
    resolve_comparison_wrong_state,
    select_stubborn_indices_for_comparison,
    estimate_effective_belief_pair,
    estimate_pair_beliefs,
    compute_resolvent,
    stubborn_belief_drift,
    compute_phi_info,
    compute_phi_stub,
    compute_theoretical_true_state_belief,
    build_threshold_table_rows,
)

__all__ = [
    "PARAM_RANGES",
    "INTEGER_PARAMS",
    "resolve_comparison_wrong_state",
    "select_stubborn_indices_for_comparison",
    "estimate_effective_belief_pair",
    "estimate_pair_beliefs",
    "compute_resolvent",
    "stubborn_belief_drift",
    "compute_phi_info",
    "compute_phi_stub",
    "compute_theoretical_true_state_belief",
    "build_threshold_table_rows",
]
