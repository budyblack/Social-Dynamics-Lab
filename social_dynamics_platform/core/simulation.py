"""Run a scenario and collect its trajectory."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from .models import OpinionModel, create_model
from .network import Network
from .population import Population
from .roles import STUBBORN
from .scenario import MAX_STEPS, Scenario, build_population

MAX_FRAMES = 500

ALL_UPDATING = "all"

StopCheck = Callable[[], bool]
"""Asked before every step of a run; the run is cancelled as soon as it returns True."""


class SimulationCancelled(Exception):
    """A run was stopped by its ``should_stop`` check (not an error of the scenario)."""


def never_stop() -> bool:
    """Default ``should_stop`` check: the run always finishes."""
    return False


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
    ``step_stats[index]`` summarises observable ``index`` at every step for the groups the
    metrics use: ``"all"`` (non-stubborn agents) and each role present.
    """

    scenario: Scenario
    model: OpinionModel
    population: Population
    times: np.ndarray
    states: np.ndarray
    step_stats: list[dict[str, StepStats]] = field(default_factory=list)

    @cached_property
    def observable(self) -> np.ndarray:
        """Default plotted quantity in [0, 1], shape ``(frames, n_agents)``."""
        return self.model.observable(self.states)

    def observable_of(self, index: int = 0) -> np.ndarray:
        """Observable ``index`` (e.g. the belief in state ``index``), shape ``(frames, n_agents)``."""
        return self.observable if index == 0 else self.model.observable(self.states, index)

    def final(self, index: int = 0) -> np.ndarray:
        """Observable ``index`` at the last frame, shape ``(n_agents,)``."""
        return self.model.observable(self.states[-1], index)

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


class _StepRecorder:
    """Min, max and mean of every observable over each group, at every step.

    Steps are buffered in chunks of ``CHUNK`` and reduced together, so memory stays
    O(CHUNK·n·observables) however long the run.
    """

    CHUNK = 256

    def __init__(self, steps: int, n_agents: int, count: int, groups: dict[str, np.ndarray]) -> None:
        self.groups = groups
        self.summary = {key: np.empty((3, steps + 1, count)) for key in groups}  # min, max, mean
        self.buffer = np.empty((min(self.CHUNK, steps + 1), n_agents, count))
        self.start = self.filled = 0

    def add(self, observed: np.ndarray) -> None:
        self.buffer[self.filled] = observed
        self.filled += 1
        if self.filled == len(self.buffer):
            self.flush()

    def flush(self) -> None:
        block, end = self.buffer[:self.filled], self.start + self.filled
        for key, agents in self.groups.items():
            values = block[:, agents]
            for row, f in enumerate((np.min, np.max, np.mean)):
                self.summary[key][row, self.start:end] = f(values, axis=1)
        self.start, self.filled = end, 0

    def stats(self) -> list[dict[str, StepStats]]:
        if self.filled:
            self.flush()
        count = self.buffer.shape[2]
        return [{key: StepStats(*s[:, :, i]) for key, s in self.summary.items()} for i in range(count)]


def prepared_model(scenario: Scenario) -> OpinionModel:
    """Model of ``scenario`` bound to its population, before any step."""
    model = create_model(scenario.model, scenario.model_params)
    model.setup(build_population(scenario, model.roles, model.traits()), scenario.streams)
    return model


def effective_networks(scenario: Scenario) -> dict[str, Network]:
    """Network each channel of ``scenario`` uses, with its unnormalised weights."""
    return prepared_model(scenario).effective_networks()


def without_unused_ties(scenario: Scenario) -> Scenario:
    """Explicit ``scenario`` without the ties no channel uses (their listener is stubborn in all)."""
    used = {(u, v) for network in effective_networks(scenario).values() for u, v, _ in network.edges}
    network = scenario.network
    edges = [(u, v, w) for u, v, w in network.edges if (u, v) in used]
    return scenario.replace(
        network=Network(network.n_agents, edges, list(network.self_weights)),
        tie_params={tie: values for tie, values in scenario.tie_params.items() if tie in used})


def simulate(
    scenario: Scenario,
    max_frames: int = MAX_FRAMES,
    should_stop: StopCheck = never_stop,
) -> SimulationResult:
    """Simulate ``scenario``, storing at most ``max_frames`` full frames.

    Frames are taken every ``ceil(T / (max_frames - 1))`` steps plus the final
    step; per-group summaries (``step_stats``) are taken at every step, so the
    metrics do not depend on ``max_frames``.

    Raises ``SimulationCancelled`` if ``should_stop()`` returns True before a step.
    """
    steps = int(scenario.steps)
    if not 1 <= steps <= MAX_STEPS:
        raise ValueError(f"The number of steps must be between 1 and {MAX_STEPS}.")
    model = create_model(scenario.model, scenario.model_params)
    population = build_population(scenario, model.roles, model.traits())
    state = model.setup(population, scenario.streams)

    recorder = _StepRecorder(steps, population.n_agents, len(model.observable_names()),
                             metric_groups(population))
    recorder.add(model.observables(state))
    stride = max(1, math.ceil(steps / max(1, max_frames - 1)))
    times, frames = [0], [state.copy()]
    for t in range(1, steps + 1):
        if should_stop():
            raise SimulationCancelled
        state = model.step(state, t)
        recorder.add(model.observables(state))
        if t % stride == 0 or t == steps:
            times.append(t)
            frames.append(state.copy())
    return SimulationResult(scenario, model, population, np.array(times), np.array(frames),
                            recorder.stats())
