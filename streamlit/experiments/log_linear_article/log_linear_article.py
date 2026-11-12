"""Log-linear article baseline experiment.

This experiment implements the basic log-linear learning model
with time-varying adjacency matrices.
"""

from ..baseline_log_linear import BaselineLogLinearExperiment


class LogLinearArticleExperiment(BaselineLogLinearExperiment):
    """Log-linear learning model with time-varying adjacency."""

    name = "streamlit_log_linear_foundations_time_varying"
    time_varying_adjacency = True


def build_experiment(**kwargs):
    """Build and return a log-linear experiment instance."""
    return LogLinearArticleExperiment().build_experiment(**kwargs)
