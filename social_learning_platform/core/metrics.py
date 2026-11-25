"""Summary metrics of a simulation, each with a plain-language description.

Final-state metrics use the last state; time metrics use the per-step group
summaries recorded by ``simulate`` (every step, not only the plotted frames).
Every metric is computed on one observable of the model: by default the opinion, or
in learning models the belief in the true state; ``index`` picks another one (the
belief in a wrong state).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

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

# Words filled into the description templates: for the default observable, and for the
# belief in another state (``{state}`` is its name, e.g. θ²).
_DEFAULT_WORDS = {
    "value": "opinion (in learning models: belief in the true state)",
    "values": "opinions (in learning models: beliefs in the true state)",
    "target": "the true state",
}
_STATE_WORDS = {"value": "belief in {state}", "values": "beliefs in {state}", "target": "{state}"}


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    description: str
    # (result, group, observable index) for a non-empty group
    compute: Callable[[SimulationResult, str, int], float]
    kinds: tuple[str, ...] = ("opinion", "belief")
    template: str = ""  # description with {value}, {values} and {target} placeholders
    state_label: str = ""  # label for the belief in another state ({state}); "" keeps ``label``

    def for_state(self, state: str) -> Metric:
        """This metric as computed on the belief in the state named ``state`` (e.g. θ²)."""
        words = {k: v.format(state=state) for k, v in _STATE_WORDS.items()}
        return replace(self, label=self.state_label.format(state=state) or self.label,
                       description=f"{self.template.format(**words)} {GROUP_NOTE}")


METRICS: Registry[Metric] = Registry("metric")


def select_agents(result: SimulationResult, group: str = ALL_UPDATING) -> np.ndarray:
    """Agent indices of a group: ``"all"`` (non-stubborn agents) or a role key."""
    if group == ALL_UPDATING:
        return result.updating_agents
    if group not in ROLES:
        raise KeyError(f"Unknown agent group '{group}'.")
    return np.flatnonzero(result.roles == group)


def _final(result: SimulationResult, group: str, index: int) -> np.ndarray:
    return result.final(index)[select_agents(result, group)]


def _stats(result: SimulationResult, group: str, index: int) -> StepStats:
    try:
        return result.step_stats[index][group]
    except (IndexError, KeyError):
        raise KeyError(f"No per-step record for agent group '{group}' and observable {index}; "
                       "use simulate().") from None


def settling_time(holds: np.ndarray) -> float:
    """First step from which ``holds`` is true until the last step (NaN if false at the end).

    ``holds[t]`` is the condition at step ``t``.
    """
    if not holds[-1]:
        return float("nan")
    misses = np.flatnonzero(~holds)
    return float(misses[-1] + 1 if misses.size else 0)


def _mean_final(result: SimulationResult, group: str, index: int) -> float:
    return float(_final(result, group, index).mean())


def _spread_final(result: SimulationResult, group: str, index: int) -> float:
    return float(_final(result, group, index).std())


def _consensus_time(result: SimulationResult, group: str, index: int) -> float:
    return settling_time(_stats(result, group, index).gap < CONSENSUS_TOLERANCE)


def _clusters(result: SimulationResult, group: str, index: int) -> float:
    final = np.sort(_final(result, group, index))
    return float(1 + np.count_nonzero(np.diff(final) > CLUSTER_GAP))


def _fraction_correct(result: SimulationResult, group: str, index: int) -> float:
    return float(np.mean(_final(result, group, index) >= CORRECT_THRESHOLD))


def _learning_time(result: SimulationResult, group: str, index: int) -> float:
    return settling_time(_stats(result, group, index).mean >= CORRECT_THRESHOLD)


_UNTIL_END = "checked at every step until the end of the run. Empty (—) if it does not hold at the end"

for _metric in (
    Metric("mean_final", "Final average", "Average final {value} of the agents.", _mean_final),
    Metric("spread_final", "Final disagreement",
           "Standard deviation of the agents' final {values}: 0 means they all agree; "
           "0.5 is the largest possible.", _spread_final),
    Metric("consensus_time", "Time to consensus",
           "First step from which the highest and the lowest {value} differ by less than "
           f"{CONSENSUS_TOLERANCE}, {_UNTIL_END}. It is 0 when the agents start within "
           f"{CONSENSUS_TOLERANCE} of each other and never drift further apart, as can happen in "
           "the learning models when every agent starts from the uniform belief.",
           _consensus_time),
    Metric("clusters", "Opinion groups",
           "Number of groups in the agents' final {values}: sort the final values and start a "
           f"new group wherever two consecutive values differ by more than {CLUSTER_GAP}. This is a simple "
           "heuristic, not the ε-based cluster count of the bounded-confidence literature "
           f"(e.g. Lorenz 2007): a continuous spread of opinions counts as one group, and groups "
           f"closer than {CLUSTER_GAP} are merged.",
           _clusters),
    Metric("fraction_correct", "Agents who learned",
           f"Share of agents whose final belief in {{target}} is at least {CORRECT_THRESHOLD}.",
           _fraction_correct, kinds=("belief",), state_label="Agents who adopted {state}"),
    Metric("learning_time", "Time to learn",
           f"First step from which the agents' average belief in {{target}} is at least "
           f"{CORRECT_THRESHOLD}, {_UNTIL_END}.", _learning_time, kinds=("belief",),
           state_label="Time to adopt {state}"),
):
    METRICS.register(replace(_metric, template=_metric.description,
                             description=f"{_metric.description.format(**_DEFAULT_WORDS)} {GROUP_NOTE}"))


def metrics_for(kind: str) -> list[Metric]:
    return [m for m in METRICS if kind in m.kinds]


def metrics_of(result: SimulationResult, index: int = 0) -> list[Metric]:
    """Metrics that apply to ``result``, labelled for observable ``index``."""
    metrics = metrics_for(result.model.observable_kind)
    if index == 0:
        return metrics
    state = result.model.observable_names()[index]
    return [m.for_state(state) for m in metrics]


def summarize(result: SimulationResult, group: str = ALL_UPDATING, index: int = 0) -> dict[str, float]:
    """All applicable metrics for one agent group (NaN when the group is empty).

    ``index`` is the observable the metrics are computed on (0: the default one). Time
    metrics are exact to the step: they use ``result.step_stats``, recorded at every step,
    so they do not depend on how many frames were stored.
    """
    empty = not select_agents(result, group).size
    return {
        m.key: (float("nan") if empty else m.compute(result, group, index))
        for m in metrics_for(result.model.observable_kind)
    }
