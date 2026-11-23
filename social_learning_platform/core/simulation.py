"""Run a scenario and collect its trajectory."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from .models import OpinionModel, create_model
from .population import Population
from .roles import STUBBORN
from .scenario import DYNAMICS_STREAM, MAX_STEPS, Scenario, build_population

MAX_FRAMES = 500

ALL_UPDATING = "all"


@dataclass(frozen=True)
class StepStats:
    """Observable of one agent group summarised at *every* step ``t = 0..T`` (index = step)."""

    minimum: np.ndarray
    maximum: np.ndarray
    mean: np.ndarray

    @property
    def gap(self) -> np.ndarray:
        """Highest minus lowest value of the group at each step."""
        return self.maximum - self.minimum


@dataclass
class SimulationResult:
    """Trajectory of one run.

    ``states`` is recorded only at the frames ``times`` (for plotting), whereas
    ``step_stats`` summarises every step for the groups the metrics use: ``"all"``
    (non-stubborn agents) and each role present.
    """

    scenario: Scenario
    model: OpinionModel
    population: Population
    times: np.ndarray
    states: np.ndarray
    step_stats: dict[str, StepStats] = field(default_factory=dict)

    @cached_property
    def observable(self) -> np.ndarray:
        """Plotted quantity in [0, 1], shape ``(frames, n_agents)``."""
        return self.model.observable(self.states)

    @property
    def roles(self) -> np.ndarray:
        return self.population.roles

    @property
    def updating_agents(self) -> np.ndarray:
        """Indices of agents that can change their opinion (non-stubborn)."""
        return np.flatnonzero(self.roles != STUBBORN)

    @property
    def step_times(self) -> np.ndarray:
        """Every simulated step ``0..T`` (the index of the ``step_stats`` arrays)."""
        return np.arange(int(self.times[-1]) + 1)


def metric_groups(population: Population) -> dict[str, np.ndarray]:
    """Agent groups summarised at every step: ``"all"`` (non-stubborn) and each role present."""
    groups = {ALL_UPDATING: np.flatnonzero(population.roles != STUBBORN)} | population.groups()
    return {key: agents for key, agents in groups.items() if agents.size}


def simulate(scenario: Scenario, max_frames: int = MAX_FRAMES) -> SimulationResult:
    """Simulate ``scenario``, storing at most ``max_frames`` full frames.

    Frames are taken every ``ceil(T / (max_frames - 1))`` steps plus the final
    step; per-group summaries (``step_stats``) are taken at every step, so the
    metrics do not depend on ``max_frames``.
    """
    steps = int(scenario.steps)
    if not 1 <= steps <= MAX_STEPS:
        raise ValueError(f"The number of steps must be between 1 and {MAX_STEPS}.")
    model = create_model(scenario.model, scenario.model_params)
    population = build_population(scenario, model.roles)
    state = model.setup(population, scenario.rng(DYNAMICS_STREAM))

    # Observable at every step (O(T·n) floats, freed after the summaries are computed).
    observed = np.empty((steps + 1, population.n_agents))
    observed[0] = model.observable(state)
    stride = max(1, math.ceil(steps / max(1, max_frames - 1)))
    times, frames = [0], [state.copy()]
    for t in range(1, steps + 1):
        state = model.step(state, t)
        observed[t] = model.observable(state)
        if t % stride == 0 or t == steps:
            times.append(t)
            frames.append(state.copy())
    step_stats = {
        key: StepStats(*(f(observed[:, agents], axis=1) for f in (np.min, np.max, np.mean)))
        for key, agents in metric_groups(population).items()
    }
    return SimulationResult(scenario, model, population, np.array(times), np.array(frames), step_stats)
