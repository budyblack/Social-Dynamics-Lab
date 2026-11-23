"""Summary metrics of a simulation, each with a plain-language description.

Final-state metrics use the last state; time metrics use the per-step group
summaries recorded by ``simulate`` (every step, not only the plotted frames).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .registry import Registry
from .roles import ROLES
from .simulation import ALL_UPDATING, SimulationResult, StepStats

CONSENSUS_TOLERANCE = 0.05
CLUSTER_GAP = 0.05
CORRECT_THRESHOLD = 0.9

GROUP_NOTE = (
    "Computed over the selected group of agents; “all” means every agent except stubborn ones."
)


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    description: str
    compute: Callable[[SimulationResult, str], float]  # (result, group) for a non-empty group
    kinds: tuple[str, ...] = ("opinion", "belief")


METRICS: Registry[Metric] = Registry("metric")


def select_agents(result: SimulationResult, group: str = ALL_UPDATING) -> np.ndarray:
    """Agent indices of a group: ``"all"`` (non-stubborn agents) or a role key."""
    if group == ALL_UPDATING:
        return result.updating_agents
    if group not in ROLES:
        raise KeyError(f"Unknown agent group '{group}'.")
    return np.flatnonzero(result.roles == group)


def _final(result: SimulationResult, group: str) -> np.ndarray:
    return result.observable[-1, select_agents(result, group)]


def _stats(result: SimulationResult, group: str) -> StepStats:
    try:
        return result.step_stats[group]
    except KeyError:
        raise KeyError(f"No per-step record for agent group '{group}'; use simulate().") from None


def settling_time(holds: np.ndarray) -> float:
    """First step from which ``holds`` is true until the last step (NaN if false at the end).

    ``holds[t]`` is the condition at step ``t``.
    """
    if not holds[-1]:
        return float("nan")
    misses = np.flatnonzero(~holds)
    return float(misses[-1] + 1 if misses.size else 0)


def _mean_final(result: SimulationResult, group: str) -> float:
    return float(_final(result, group).mean())


def _spread_final(result: SimulationResult, group: str) -> float:
    return float(_final(result, group).std())


def _consensus_time(result: SimulationResult, group: str) -> float:
    return settling_time(_stats(result, group).gap < CONSENSUS_TOLERANCE)


def _clusters(result: SimulationResult, group: str) -> float:
    final = np.sort(_final(result, group))
    return float(1 + np.count_nonzero(np.diff(final) > CLUSTER_GAP))


def _fraction_correct(result: SimulationResult, group: str) -> float:
    return float(np.mean(_final(result, group) >= CORRECT_THRESHOLD))


def _learning_time(result: SimulationResult, group: str) -> float:
    return settling_time(_stats(result, group).mean >= CORRECT_THRESHOLD)


_VALUE = "opinion (in learning models: belief in the true state)"
_VALUES = "opinions (in learning models: beliefs in the true state)"
_UNTIL_END = "checked at every step until the end of the run. Empty (—) if it does not hold at the end"

for _metric in (
    Metric("mean_final", "Final average", f"Average final {_VALUE} of the agents.", _mean_final),
    Metric("spread_final", "Final disagreement",
           f"Standard deviation of the agents' final {_VALUES}: 0 means they all agree; "
           "0.5 is the largest possible.", _spread_final),
    Metric("consensus_time", "Time to consensus",
           f"First step from which the highest and the lowest {_VALUE} differ by less than "
           f"{CONSENSUS_TOLERANCE}, {_UNTIL_END}. In the learning models all non-stubborn agents "
           f"start with the same beliefs, so this time is 0 if they never drift {CONSENSUS_TOLERANCE} "
           "or more apart.",
           _consensus_time),
    Metric("clusters", "Opinion groups",
           f"Number of groups in the agents' final {_VALUES}: sort the final values and start a "
           f"new group wherever two consecutive values differ by more than {CLUSTER_GAP}. This is a simple "
           "heuristic, not the ε-based cluster count of the bounded-confidence literature "
           f"(e.g. Lorenz 2007): a continuous spread of opinions counts as one group, and groups "
           f"closer than {CLUSTER_GAP} are merged.",
           _clusters),
    Metric("fraction_correct", "Agents who learned",
           f"Share of agents whose final belief in the true state is at least {CORRECT_THRESHOLD}.",
           _fraction_correct, kinds=("belief",)),
    Metric("learning_time", "Time to learn",
           f"First step from which the agents' average belief in the true state is at least "
           f"{CORRECT_THRESHOLD}, {_UNTIL_END}.", _learning_time, kinds=("belief",)),
):
    METRICS.register(Metric(_metric.key, _metric.label, f"{_metric.description} {GROUP_NOTE}",
                            _metric.compute, _metric.kinds))


def metrics_for(kind: str) -> list[Metric]:
    return [m for m in METRICS if kind in m.kinds]


def summarize(result: SimulationResult, group: str = ALL_UPDATING) -> dict[str, float]:
    """All applicable metrics for one agent group (NaN when the group is empty).

    Time metrics are exact to the step: they use ``result.step_stats``, recorded at
    every step, so they do not depend on how many frames were stored.
    """
    empty = not select_agents(result, group).size
    return {
        m.key: (float("nan") if empty else m.compute(result, group))
        for m in metrics_for(result.model.observable_kind)
    }
