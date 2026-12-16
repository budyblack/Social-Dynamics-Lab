"""Simulation engine: models, networks, scenarios, metrics, theory. No UI dependencies."""

from .ensemble import Ensemble, run_ensemble, seed_range
from .metrics import METRICS, summarize
from .models import MODELS, OpinionModel, create_model
from .network import TOPOLOGIES, Network, generate_network
from .presets import PRESETS
from .randomness import Streams
from .roles import ROLES
from .scenario import Scenario, build_population
from .simulation import SimulationResult, simulate
from .sweep import SweepAxis, run_sweep, sweepable_parameters

__all__ = [
    "METRICS", "MODELS", "PRESETS", "ROLES", "TOPOLOGIES",
    "Ensemble", "Network", "OpinionModel", "Scenario", "SimulationResult", "Streams", "SweepAxis",
    "build_population", "create_model", "generate_network", "run_ensemble", "run_sweep",
    "seed_range", "simulate", "summarize", "sweepable_parameters",
]
