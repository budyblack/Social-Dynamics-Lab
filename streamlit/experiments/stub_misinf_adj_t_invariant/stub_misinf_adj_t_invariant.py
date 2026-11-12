"""A-Invariant Malicious experiment.

This experiment implements theoretical predictions for consensus dynamics
with malicious agents that actively attack convergence (adversarial agents).
"""

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from typing import Dict

from ..baseline_log_linear import BaselineLogLinearExperiment
from .theoretical_table import render_theoretical_threshold_table
from .theory_comparison import render_theory_comparison


class StubMisinfAdjTimeInvariant(BaselineLogLinearExperiment):
    """Model with malicious agents in an A-invariant (time-invariant) setting."""

    name = "a_inv_malicious"
    time_varying_adjacency = False

    ATTACK_SAME = "All stubborn and malicious agents attack the same wrong state"
    ATTACK_DISTRIBUTED = "Distributed attack"

    def __init__(self):
        self.stubborn_attack_type = self.ATTACK_SAME
        self.comparison_wrong_state = None
        self._current_malicious_ratio = 0.0
        self._current_malicious_indices = np.array([], dtype=int)
        self._current_informative_indices = np.array([], dtype=int)
        self._last_stubborn_wrong_state_choices = np.array([], dtype=int)
        self._last_malicious_wrong_state_choices = np.array([], dtype=int)

    def render_sidebar_options(self, params=None):
        if params is None:
            params = {}

        n_states = int(params.get("n_states", 3))
        true_state = 0
        wrong_states = [s for s in range(n_states) if s != true_state]

        informative_ratio = float(params.get("informative_ratio", 0.0))
        stubborn_ratio = float(params.get("stubborn_ratio", 0.0))
        max_malicious_ratio = max(0.0, 1.0 - informative_ratio - stubborn_ratio)
        default_malicious_ratio = min(0.05, max_malicious_ratio)

        malicious_ratio = st.sidebar.slider(
            "Malicious ratio",
            min_value=0.0,
            max_value=float(max_malicious_ratio),
            value=float(default_malicious_ratio),
            step=0.01,
            key=f"{self.name}_malicious_ratio",
        )

        malicious_arrival_prob = st.sidebar.slider(
            "Malicious arrival probability",
            min_value=0.0,
            max_value=1.0,
            value=float(params.get("informative_arrival_prob", 1.0)),
            step=0.01,
            key=f"{self.name}_malicious_arrival_prob",
        )

        stubborn_attack_type = st.sidebar.selectbox(
            "Coordinated attack type",
            options=[self.ATTACK_SAME, self.ATTACK_DISTRIBUTED],
            index=0,
            key=f"{self.name}_stubborn_attack_type",
        )

        comparison_wrong_state = None
        if stubborn_attack_type == self.ATTACK_DISTRIBUTED and wrong_states:
            comparison_wrong_state = st.sidebar.selectbox(
                "State k to compare against θ*",
                options=wrong_states,
                index=0,
                key=f"{self.name}_comparison_wrong_state",
            )

        return {
            "malicious_ratio": malicious_ratio,
            "malicious_arrival_prob": malicious_arrival_prob,
            "stubborn_attack_type": stubborn_attack_type,
            "comparison_wrong_state": comparison_wrong_state,
        }

    def get_extra_build_kwargs(self, params):
        return {
            "malicious_ratio": params.get("malicious_ratio", 0.0),
            "malicious_arrival_prob": params.get("malicious_arrival_prob"),
            "stubborn_attack_type": params.get("stubborn_attack_type", self.ATTACK_SAME),
            "comparison_wrong_state": params.get("comparison_wrong_state"),
        }

    def compute_agent_partitions(
        self,
        n_agents,
        informative_ratio=1.0,
        stubborn_ratio=0.0,
    ):
        n_informative = int(round(n_agents * informative_ratio))
        n_stubborn = int(round(n_agents * stubborn_ratio))
        n_malicious = int(round(n_agents * self._current_malicious_ratio))

        n_informative = int(np.clip(n_informative, 0, n_agents))
        n_stubborn = int(np.clip(n_stubborn, 0, n_agents))
        n_malicious = int(np.clip(n_malicious, 0, n_agents))

        if n_informative + n_malicious + n_stubborn > n_agents:
            raise ValueError(
                "Informative, malicious and stubborn agents exceed total agents: "
                f"{n_informative} + {n_malicious} + {n_stubborn} > {n_agents}"
            )

        informative_indices = np.arange(n_informative)
        malicious_start = n_informative
        malicious_end = n_informative + n_malicious
        malicious_indices = np.arange(malicious_start, malicious_end)
        stubborn_indices = np.arange(n_agents - n_stubborn, n_agents)
        normal_indices = np.arange(malicious_end, n_agents - n_stubborn)

        self._current_informative_indices = informative_indices
        self._current_malicious_indices = malicious_indices

        return informative_indices, stubborn_indices, normal_indices

    def _draw_attack_targets(self, n_targets, n_states, true_state, rng):
        if n_targets <= 0:
            return np.array([], dtype=int)

        wrong_states = np.array([s for s in range(n_states) if s != true_state], dtype=int)
        if wrong_states.size == 0:
            return np.full(n_targets, true_state, dtype=int)

        if self.stubborn_attack_type == self.ATTACK_DISTRIBUTED:
            return rng.choice(wrong_states, size=n_targets, replace=True)

        shared_wrong = int(wrong_states[0])
        return np.full(n_targets, shared_wrong, dtype=int)

    def generate_likelihoods(
        self,
        n_agents,
        n_states,
        n_signals,
        true_state,
        informative_indices,
        rng,
        bias=0.75,
    ):
        if n_signals < n_states:
            raise ValueError(
                "The log-linear setup requires at least one distinct anchor signal per state: "
                f"n_signals ({n_signals}) must be >= n_states ({n_states})."
            )
        if not (0.0 < bias < 1.0):
            raise ValueError("bias must be in (0, 1) for strictly informative full-support likelihoods.")

        informative_set = set(np.asarray(self._current_informative_indices, dtype=int).tolist())
        malicious_indices = np.asarray(self._current_malicious_indices, dtype=int)
        malicious_set = set(malicious_indices.tolist())

        malicious_wrong_state_choices = self._draw_attack_targets(
            len(malicious_indices),
            n_states,
            true_state,
            rng,
        )
        self._last_malicious_wrong_state_choices = np.asarray(malicious_wrong_state_choices, dtype=int)
        malicious_wrong_by_agent = {
            int(agent): int(state)
            for agent, state in zip(malicious_indices, malicious_wrong_state_choices)
        }

        likelihoods = np.zeros((n_agents, n_states, n_signals), dtype=float)
        baseline = np.ones(n_signals, dtype=float) / n_signals
        likelihoods[:, :, :] = baseline

        for i in range(n_agents):
            if i in informative_set:
                for theta in range(n_states):
                    row = np.full(n_signals, (1.0 - bias) / (n_signals - 1), dtype=float)
                    anchor_signal = theta
                    row[anchor_signal] = bias
                    likelihoods[i, theta, :] = self._normalize_probabilities(row)

            if i in malicious_set:
                attacked_state = malicious_wrong_by_agent.get(int(i), None)
                if attacked_state is not None:
                    for theta in range(n_states):
                        row = np.full(n_signals, (1.0 - bias) / (n_signals - 1), dtype=float)
                        anchor_signal = theta
                        row[anchor_signal] = bias

                        if theta == attacked_state:
                            bias_value = min(0.9, bias * 2)
                            row = np.full(n_signals, (1.0 - bias_value) / (n_signals - 1), dtype=float)
                            row[anchor_signal] = bias_value
                            likelihoods[i, theta, :] = self._normalize_probabilities(row)
                        elif theta == true_state:
                            bias_value = max(0.1, bias / 2)
                            row = np.full(n_signals, (1.0 - bias_value) / (n_signals - 1), dtype=float)
                            row[anchor_signal] = bias_value
                            likelihoods[i, theta, :] = self._normalize_probabilities(row)

        return likelihoods

    def apply_stubborn_beliefs(self, initial_beliefs, stubborn_indices, true_theta, stubborn_bias, rng):
        if stubborn_bias is None or len(stubborn_indices) == 0:
            self._last_stubborn_wrong_state_choices = np.array([], dtype=int)
            return initial_beliefs

        n_states = initial_beliefs.shape[1]
        stubborn_indices = np.asarray(stubborn_indices, dtype=int)
        initial_beliefs[stubborn_indices, :] = (1.0 - stubborn_bias) / (n_states - 1)

        wrong_state_choices = self._draw_attack_targets(
            len(stubborn_indices),
            n_states,
            true_theta,
            rng,
        )
        self._last_stubborn_wrong_state_choices = np.asarray(wrong_state_choices, dtype=int)
        initial_beliefs[stubborn_indices, wrong_state_choices] = stubborn_bias

        return initial_beliefs

    def build_experiment(
        self,
        malicious_ratio=0.0,
        malicious_arrival_prob=None,
        stubborn_attack_type=ATTACK_SAME,
        comparison_wrong_state=None,
        **kwargs,
    ):
        self.stubborn_attack_type = stubborn_attack_type
        self.comparison_wrong_state = comparison_wrong_state
        self._current_malicious_ratio = float(malicious_ratio)
        self._current_malicious_indices = np.array([], dtype=int)
        self._current_informative_indices = np.array([], dtype=int)
        self._last_stubborn_wrong_state_choices = np.array([], dtype=int)
        self._last_malicious_wrong_state_choices = np.array([], dtype=int)

        informative_ratio = float(kwargs.get("informative_ratio", 0.0))
        stubborn_ratio = float(kwargs.get("stubborn_ratio", 0.0))
        if informative_ratio + self._current_malicious_ratio + stubborn_ratio > 1.0 + 1e-12:
            raise ValueError(
                "informative_ratio + malicious_ratio + stubborn_ratio must be <= 1.0"
            )

        config = super().build_experiment(**kwargs)

        malicious_indices = np.asarray(self._current_malicious_indices, dtype=int)
        informative_indices = np.asarray(self._current_informative_indices, dtype=int)

        resolved_malicious_arrival = (
            kwargs.get("informative_arrival_prob", 1.0)
            if malicious_arrival_prob is None
            else float(malicious_arrival_prob)
        )
        config["arrival_probs"][malicious_indices] = resolved_malicious_arrival

        config["informative_indices"] = informative_indices
        config["malicious_indices"] = malicious_indices
        config["stubborn_attack_type"] = stubborn_attack_type
        config["comparison_wrong_state"] = comparison_wrong_state
        config["stubborn_wrong_state_choices"] = np.asarray(
            self._last_stubborn_wrong_state_choices,
            dtype=int,
        )
        config["malicious_wrong_state_choices"] = np.asarray(
            self._last_malicious_wrong_state_choices,
            dtype=int,
        )
        config["build_kwargs"]["malicious_ratio"] = float(self._current_malicious_ratio)
        config["build_kwargs"]["malicious_arrival_prob"] = float(resolved_malicious_arrival)
        config["build_kwargs"]["stubborn_attack_type"] = stubborn_attack_type
        config["build_kwargs"]["comparison_wrong_state"] = comparison_wrong_state

        n_agents = int(config["adjacency"].shape[0])
        signal_source_states = np.full(n_agents, int(config["true_theta"]), dtype=int)
        if malicious_indices.size > 0 and self._last_malicious_wrong_state_choices.size == malicious_indices.size:
            signal_source_states[malicious_indices] = self._last_malicious_wrong_state_choices
        config["signal_source_states"] = signal_source_states

        return config

    def run_experiment_from_config(self, config):
        history_np, _ = super().run_experiment_from_config(config)

        informative_indices = np.asarray(config.get("informative_indices", []), dtype=int)
        malicious_indices = np.asarray(config.get("malicious_indices", []), dtype=int)
        stubborn_indices = np.asarray(config.get("stubborn_indices", []), dtype=int)

        all_indices = np.arange(config["adjacency"].shape[0])
        non_normal_indices = np.union1d(np.union1d(informative_indices, malicious_indices), stubborn_indices)
        normal_indices = np.setdiff1d(all_indices, non_normal_indices)

        groups = {
            "Informative": informative_indices,
            "Malicious": malicious_indices,
            "Stubborn": stubborn_indices,
            "Normal": normal_indices,
        }
        return history_np, groups

    def render_post_simulation(self, config, params, history_np):
        render_theoretical_threshold_table(config, params, history_np, table_height=300)
        st.divider()
        render_theory_comparison(config, params, self)
        st.divider()


def build_experiment(**kwargs):
    """Build and return an A-invariant malicious experiment instance."""
    return StubMisinfAdjTimeInvariant().build_experiment(**kwargs)

