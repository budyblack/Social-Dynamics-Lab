"""Adjacent invariable theory experiment.

This experiment implements theoretical predictions for consensus dynamics
with invariable adjacency matrices and distributed stubborn agents.
"""

import numpy as np
import streamlit as st

from ..baseline_log_linear import BaselineLogLinearExperiment
from .theoretical_table import render_theoretical_threshold_table


class StubAdjTimeInvariant(BaselineLogLinearExperiment):
    """Theoretical model with adjacent invariable (time-invariant) adjacency."""

    name = "theoretical_model_adj_invariable"
    time_varying_adjacency = False

    ATTACK_SAME = "All stubborn agents attack the same wrong state"
    ATTACK_DISTRIBUTED = "Distributed attack"

    def __init__(self):
        self.stubborn_attack_type = self.ATTACK_SAME
        self.comparison_wrong_state = None
        self._last_wrong_state_choices = np.array([], dtype=int)

    def render_sidebar_options(self, params=None):
        if params is None:
            params = {}

        n_states = int(params.get("n_states", 2))
        true_state = 0
        wrong_states = [s for s in range(n_states) if s != true_state]

        stubborn_attack_type = st.sidebar.selectbox(
            "Stubborn attack type",
            options=[self.ATTACK_SAME, self.ATTACK_DISTRIBUTED],
            index=0,
            key=f"{self.name}_stubborn_attack_type",
        )

        comparison_wrong_state = None
        if stubborn_attack_type == self.ATTACK_DISTRIBUTED and wrong_states:
            comparison_wrong_state = st.sidebar.selectbox(
                "State to compare against θ*",
                options=wrong_states,
                index=0,
                key=f"{self.name}_comparison_wrong_state",
            )

        return {
            "stubborn_attack_type": stubborn_attack_type,
            "comparison_wrong_state": comparison_wrong_state,
        }

    def get_extra_build_kwargs(self, params):
        return {
            "stubborn_attack_type": params.get("stubborn_attack_type", self.ATTACK_SAME),
            "comparison_wrong_state": params.get("comparison_wrong_state"),
        }

    def render_post_simulation(self, config, params, history_np):
        render_theoretical_threshold_table(config, params, history_np, table_height=280)

    def apply_stubborn_beliefs(self, initial_beliefs, stubborn_indices, true_theta, stubborn_bias, rng):
        if stubborn_bias is None or len(stubborn_indices) == 0:
            self._last_wrong_state_choices = np.array([], dtype=int)
            return initial_beliefs

        n_states = initial_beliefs.shape[1]
        states = np.arange(n_states)
        wrong_states = np.delete(states, true_theta)

        initial_beliefs[stubborn_indices, :] = (1.0 - stubborn_bias) / (n_states - 1)

        if self.stubborn_attack_type == self.ATTACK_DISTRIBUTED:
            wrong_state_choices = rng.choice(wrong_states, size=len(stubborn_indices), replace=True)
        else:
            wrong_state_choices = np.full(len(stubborn_indices), wrong_states[0], dtype=int)

        self._last_wrong_state_choices = np.asarray(wrong_state_choices, dtype=int)
        initial_beliefs[stubborn_indices, wrong_state_choices] = stubborn_bias

        return initial_beliefs

    def build_experiment(self, stubborn_attack_type=ATTACK_SAME, comparison_wrong_state=None, **kwargs):
        self.stubborn_attack_type = stubborn_attack_type
        self.comparison_wrong_state = comparison_wrong_state
        self._last_wrong_state_choices = np.array([], dtype=int)
        config = super().build_experiment(**kwargs)
        config["stubborn_attack_type"] = stubborn_attack_type
        config["comparison_wrong_state"] = comparison_wrong_state
        config["wrong_state_choices"] = np.asarray(self._last_wrong_state_choices, dtype=int)
        config["build_kwargs"]["stubborn_attack_type"] = stubborn_attack_type
        config["build_kwargs"]["comparison_wrong_state"] = comparison_wrong_state
        return config


def build_experiment(**kwargs):
    """Build and return an adjacent invariable theory experiment instance."""
    return StubAdjTimeInvariant().build_experiment(**kwargs)
