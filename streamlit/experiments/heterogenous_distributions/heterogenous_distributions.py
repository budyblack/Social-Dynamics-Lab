"""Heterogeneous distributions experiment.

This experiment implements agents with heterogeneous signal distributions,
where agents receive different quality signals based on their type.
"""

import numpy as np

from ..baseline_log_linear import BaselineLogLinearExperiment


class HeterogenousDistributionsExperiment(BaselineLogLinearExperiment):
    """Experiment with heterogeneous signal distributions across agent types."""

    name = "streamlit_informative_and_stubborn"
    time_varying_adjacency = True

    def generate_likelihoods(
        self,
        n_agents,
        n_states,
        n_signals,
        true_state,
        informative_indices,
        rng,
        bias=0.2,
    ):
        """Generate state-conditioned likelihoods with heterogeneous distributions.
        
        Informative agents receive Dirichlet-distributed signals that depend on
        the true state, while non-informative agents receive uniform signals.
        """
        likelihoods = np.full((n_agents, n_states, n_signals), 1.0 / n_signals)

        for i in informative_indices:
            for theta in range(n_states):
                if theta == true_state:
                    row = np.zeros(n_signals)
                    remaining = rng.dirichlet(np.ones(n_signals - 1)) * (1.0 - bias)
                    row[np.arange(n_signals) != true_state] = remaining
                    row[true_state] = bias
                else:
                    row = rng.dirichlet(np.ones(n_signals))

                likelihoods[i, theta, :] = row

        return likelihoods


def build_experiment(**kwargs):
    """Build and return a heterogeneous distributions experiment instance."""
    return HeterogenousDistributionsExperiment().build_experiment(**kwargs)
