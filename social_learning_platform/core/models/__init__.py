"""Model registry. Importing a module registers its models in ``MODELS``."""

from . import opinion_dynamics, shared_interpretations, social_learning  # noqa: F401  (registration side effect)
from .base import MODELS, OpinionModel, create_model

__all__ = ["MODELS", "OpinionModel", "create_model"]
