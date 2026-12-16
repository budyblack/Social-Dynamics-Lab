"""Analytical predictions to compare against simulations."""

from ..models.shared_interpretations import SharedInterpretationLearning
from ..simulation import SimulationResult
from . import log_linear, shared_interpretations
from .log_linear import TheoryReport

__all__ = ["TheoryReport", "analyze"]


def analyze(result: SimulationResult) -> TheoryReport:
    """Theory vs simulation for the run's model (not applicable for models without a theory)."""
    if isinstance(result.model, SharedInterpretationLearning):
        return shared_interpretations.analyze(result)
    return log_linear.analyze(result)
