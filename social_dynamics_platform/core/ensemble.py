"""Repeated runs of one scenario over a range of seeds, summarised across seeds.

Every run uses the same scenario except for the seed, so the runs differ only in what the
seed draws (see ``randomness``): with an explicit network, the initial values that are not
set by hand and the random events during the run. Summaries across seeds are the mean and
sample quantiles with linear interpolation (numpy's default, type 7 in Hyndman & Fan 1996).

Reference: Hyndman, R. J., & Fan, Y. (1996). Sample quantiles in statistical packages.
*The American Statistician*, 50(4), 361–365. https://doi.org/10.1080/00031305.1996.10473566
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd

from .metrics import select_agents, summarize
from .scenario import SCENARIO_PARAMETERS, Scenario
from .simulation import MAX_FRAMES, SimulationResult, StopCheck, never_stop, simulate

MAX_SEEDS = 100
MAX_ENSEMBLE_BYTES = 256 * 2**20  # stored trajectories of all seeds together

# Band drawn around the mean: key -> (label, lower quantile, upper quantile).
BANDS: dict[str, tuple[str, float, float]] = {
    "50": ("Middle 50% (25th–75th percentile)", 0.25, 0.75),
    "90": ("Middle 90% (5th–95th percentile)", 0.05, 0.95),
    "all": ("Full range (minimum–maximum)", 0.0, 1.0),
}
DEFAULT_BAND = "90"


def seed_range(first: object, last: object) -> list[int]:
    """Seeds ``first..last`` (both included); ``ValueError`` with a readable reason if invalid."""
    spec = SCENARIO_PARAMETERS["seed"]
    bounds = []
    for name, value in (("first", first), ("last", last)):
        try:
            number = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            number = float("nan")
        if isinstance(value, bool) or not number.is_integer():
            raise ValueError(f"The {name} seed must be a whole number.")
        bounds.append(int(number))
    low, high = bounds
    if not spec.minimum <= low <= spec.maximum or not spec.minimum <= high <= spec.maximum:
        raise ValueError(f"Seeds must be between {spec.minimum:g} and {spec.maximum:g}.")
    if low > high:
        raise ValueError("The first seed must not be larger than the last seed.")
    if high - low + 1 > MAX_SEEDS:
        raise ValueError(f"At most {MAX_SEEDS} seeds per run; you chose {high - low + 1}.")
    return list(range(low, high + 1))


@dataclass(frozen=True)
class Spread:
    """Distribution across seeds at each position: mean, median and a quantile band.

    ``defined`` counts the seeds with a value (metrics can be undefined, NaN, in some runs);
    the statistics use only those seeds and are NaN where none has a value.
    """

    mean: np.ndarray
    median: np.ndarray
    low: np.ndarray
    high: np.ndarray
    defined: np.ndarray
    runs: int


def spread(values: np.ndarray, band: str = DEFAULT_BAND) -> Spread:
    """Summarise ``values`` across seeds (axis 0), ignoring NaN entries."""
    _, lower, upper = BANDS[band]
    values = np.asarray(values, dtype=float)
    with warnings.catch_warnings():  # an all-NaN column gives NaN, which is what we want
        warnings.simplefilter("ignore", RuntimeWarning)
        return Spread(
            mean=np.nanmean(values, axis=0),
            median=np.nanmedian(values, axis=0),
            low=np.nanquantile(values, lower, axis=0),
            high=np.nanquantile(values, upper, axis=0),
            defined=np.sum(~np.isnan(values), axis=0),
            runs=values.shape[0],
        )


def _stored_bytes(result: SimulationResult) -> int:
    return int(result.states.nbytes + result.observable.nbytes)


@dataclass(frozen=True)
class Ensemble:
    """Runs of one scenario, one per seed, on a common time grid; ``runs[0]`` is the reference.

    A single run is an ensemble of one seed, so every view can treat both cases alike.
    """

    runs: tuple[SimulationResult, ...]
    # Stacked observable of the last other index asked for (one slot keeps memory bounded).
    _other: dict[int, np.ndarray] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.runs:
            raise ValueError("An ensemble needs at least one run.")
        first = self.runs[0]
        for run in self.runs[1:]:
            if run.population.n_agents != first.population.n_agents or not np.array_equal(run.times, first.times):
                raise ValueError("All runs of an ensemble must have the same agents and time grid.")

    @property
    def reference(self) -> SimulationResult:
        """The run of the first seed (used by views that show one run)."""
        return self.runs[0]

    @property
    def seeds(self) -> list[int]:
        return [int(run.scenario.seed) for run in self.runs]

    @property
    def is_single(self) -> bool:
        return len(self.runs) == 1

    @property
    def times(self) -> np.ndarray:
        return self.reference.times

    @property
    def roles(self) -> np.ndarray:
        return self.reference.roles

    @cached_property
    def observables(self) -> np.ndarray:
        """Observable of every run, shape ``(seeds, frames, n_agents)``."""
        return np.stack([run.observable for run in self.runs])

    def observables_of(self, index: int = 0) -> np.ndarray:
        """Observable ``index`` of every run, shape ``(seeds, frames, n_agents)``."""
        if index == 0:
            return self.observables
        stacked = self._other.get(index)
        if stacked is None:
            stacked = np.stack([run.observable_of(index) for run in self.runs])
            self._other.clear()
            self._other[index] = stacked
        return stacked

    @property
    def nbytes(self) -> int:
        return sum(_stored_bytes(run) for run in self.runs)

    def group_series(self, agents: np.ndarray, index: int = 0) -> np.ndarray:
        """Mean observable ``index`` of ``agents`` in each run over time, shape ``(seeds, frames)``."""
        return self.observables_of(index)[:, :, agents].mean(axis=2)

    def agent_series(self, agent: int, index: int = 0) -> np.ndarray:
        """Observable ``index`` of one agent in each run over time, shape ``(seeds, frames)``."""
        return self.observables_of(index)[:, :, agent]

    def metric_table(self, groups: Sequence[str], index: int = 0) -> pd.DataFrame:
        """One row per (seed, group) with every applicable metric on observable ``index``."""
        rows = [
            {"seed": int(run.scenario.seed), "group": group} | summarize(run, group, index)
            for run in self.runs for group in groups if select_agents(run, group).size
        ]
        return pd.DataFrame(rows)


def run_ensemble(
    scenario: Scenario,
    seeds: Sequence[int],
    max_frames: int = MAX_FRAMES,
    max_bytes: int = MAX_ENSEMBLE_BYTES,
    should_stop: StopCheck = never_stop,
) -> Ensemble:
    """Simulate ``scenario`` once per seed, in the order given.

    Raises ``ValueError`` if a run fails or if keeping several runs would exceed ``max_bytes``
    (estimated from the first run, before simulating the others). A single seed is never refused.
    ``should_stop`` cancels the whole ensemble (see ``simulate``).
    """
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise ValueError("Choose at least one seed.")
    first = simulate(scenario.replace(seed=seeds[0]), max_frames, should_stop)
    estimate = _stored_bytes(first) * len(seeds)
    if len(seeds) > 1 and estimate > max_bytes:
        raise ValueError(
            f"{len(seeds)} seeds of this scenario would need about {estimate / 2**20:.0f} MB of "
            f"memory (limit {max_bytes / 2**20:.0f} MB). Use fewer seeds, agents or steps.")
    runs = [first, *(simulate(scenario.replace(seed=s), max_frames, should_stop) for s in seeds[1:])]
    return Ensemble(tuple(runs))
