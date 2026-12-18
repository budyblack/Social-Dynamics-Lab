"""Parameter sweeps: re-run a scenario over a grid of values and seeds.

An axis varies one setting of the scenario, addressed by a path ``section.key`` (see
``Scenario.with_value``). A numeric setting takes evenly spaced values on its grid. A setting
with named options (a choice or an on/off switch) takes a chosen subset of its options.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

from .metrics import ALL_UPDATING, select_agents, summarize
from .models import MODELS
from .network import TOPOLOGIES, WEIGHTING_PARAMETER, topology_parameter
from .parameters import CUSTOM, Parameter, resolve
from .roles import REGULAR
from .scenario import (
    SCENARIO_PARAMETERS,
    Scenario,
    composition_parameter,
    placement_parameter,
)
from .simulation import StopCheck, never_stop, simulate

MAX_RUNS = 3000
SWEEP_FRAMES = 200

# Sections of the sweepable settings, in the order of the playground's scenario panel.
SECTIONS = {"model": "Model", "network": "Network", "agents": "Agents", "simulation": "Simulation"}
SWITCH_CHOICES = ((True, "On"), (False, "Off"))
TOPOLOGY_PATH = "scenario.topology"

# On an edited network the self-confidence is set per agent: a sweep gives every agent the value.
EXPLICIT_SELF_WEIGHT = dataclasses.replace(
    SCENARIO_PARAMETERS["self_weight"], label="Self-confidence of every agent",
    hint="Weight of each agent's own opinion. It replaces the values set on single agents.",
    help=SCENARIO_PARAMETERS["self_weight"].help + " On an edited network every agent gets this "
         "value, which replaces the self-confidence set on single agents.",
)


def short_label(text: str) -> str:
    """Name of an option without its explanation (the text before the first colon)."""
    return text.split(":")[0].strip()


def axis_choices(parameter: Parameter) -> tuple[tuple[Any, str], ...]:
    """Options of a switch or choice parameter, with short labels."""
    if parameter.kind == "bool":
        return SWITCH_CHOICES
    return tuple((key, short_label(text)) for key, text in parameter.choices)


@dataclass(frozen=True)
class SweepAxis:
    """One swept setting: its path, its specification and the values simulated, in order."""

    path: str
    parameter: Parameter
    values: tuple

    @property
    def is_numeric(self) -> bool:
        return self.parameter.is_numeric

    def labels(self) -> tuple[str, ...]:
        """Display label of each value."""
        if self.is_numeric:
            return tuple(f"{v:g}" for v in self.values)
        names = dict(axis_choices(self.parameter))
        return tuple(names[v] for v in self.values)

    @classmethod
    def linspace(cls, path: str, parameter: Parameter, low: float, high: float, points: int) -> SweepAxis:
        """Up to ``points`` evenly spaced values in ``[low, high]`` (clipped to the parameter range).

        Values are snapped to the parameter's grid (``minimum + j * step``) and clipped
        to its range, so the axis only shows values that are actually simulated;
        duplicates created by snapping are dropped (order kept), so the axis may
        have fewer than ``points`` values.
        """
        if not parameter.is_numeric:
            raise ValueError(f"{parameter.label}: choose its options, not a range.")
        low, high = (_clip(float(v), parameter) for v in (low, high))
        raw = np.linspace(low, high, max(2, int(points)))
        values = dict.fromkeys(parameter.coerce(snap(v, parameter)) for v in raw)
        return cls(path, parameter, tuple(values))

    @classmethod
    def options(cls, path: str, parameter: Parameter, values: Iterable[Any]) -> SweepAxis:
        """The chosen options of a switch or choice parameter, in the parameter's order."""
        if parameter.is_numeric:
            raise ValueError(f"{parameter.label}: enter a range, not options.")
        chosen, allowed = list(values), [key for key, _ in axis_choices(parameter)]
        unknown = [v for v in chosen if v not in allowed]
        if unknown:
            raise ValueError(f"{parameter.label}: '{unknown[0]}' is not one of the options.")
        ordered = tuple(key for key in allowed if key in chosen)
        if not ordered:
            raise ValueError(f"{parameter.label}: choose at least one option.")
        return cls(path, parameter, ordered)


def _clip(value: float, parameter: Parameter) -> float:
    lo, hi = parameter.minimum, parameter.maximum
    return float(np.clip(value, -np.inf if lo is None else lo, np.inf if hi is None else hi))


def _decimals(number: float) -> int:
    exponent = Decimal(repr(float(number))).normalize().as_tuple().exponent
    return max(0, -int(exponent))


def snap(value: float, parameter: Parameter) -> float:
    """Nearest in-range grid value ``minimum + j * step``, rounded to the grid's decimals.

    Rounding removes float noise such as ``0.30000000000000004``. Parameters
    without a step are only rounded to 12 decimals.
    """
    lo, hi, step = parameter.minimum, parameter.maximum, parameter.step
    value = _clip(value, parameter)
    if not step:
        return round(value, 12)
    origin = float(lo or 0.0)
    j = round((value - origin) / step)
    if hi is not None and origin + j * step > hi + 1e-9:  # keep inside an off-grid maximum
        j -= 1
    return round(origin + j * step, max(_decimals(step), _decimals(origin)))


def sweep_section(path: str, parameter: Parameter) -> str:
    """Key in ``SECTIONS`` of the playground section a swept setting belongs to."""
    section = path.partition(".")[0]
    if section == "model_params":
        return parameter.section
    if section in ("composition", "placement"):
        return "agents"
    if path == "scenario.steps":
        return "simulation"
    return "network"  # topology and its settings, number of agents, trust, self-confidence


def _as_axis(param: Parameter, parameters: Sequence[Parameter], values: Mapping[str, Any]) -> Parameter | None:
    """``param`` as a sweep axis, or ``None`` if it cannot be one.

    Per-agent distributions are not single values. A choice keeps its Custom option only
    when ``values`` define the agent groups it hands over to, and needs two options left.
    """
    if param.is_numeric or param.kind == "bool":
        return param
    if param.kind != "choice":
        return None
    groups = {p.owner: p.key for p in parameters if p.kind == "distribution"}
    choices = tuple((key, text) for key, text in param.choices
                    if key != CUSTOM or values.get(groups.get(param.key, "")))
    return dataclasses.replace(param, choices=choices) if len(choices) > 1 else None


def sweepable_parameters(scenario: Scenario) -> dict[str, Parameter]:
    """Settings a sweep can vary for this base scenario, keyed by path, ordered by section.

    A model parameter is offered only if the base scenario uses it (``Parameter.shown``):
    one that the other choices switch off would give flat results. On an explicit (edited)
    network the ties and roles stay as drawn: only the model parameters, the self-confidence
    of every agent and the number of steps can vary.
    """
    model = MODELS.get(scenario.model)
    used = resolve(model.parameters, scenario.model_params)
    options: dict[str, Parameter] = {}
    for param in model.parameters:
        axis = _as_axis(param, model.parameters, scenario.model_params)
        if axis is not None and param.shown(used):
            options[f"model_params.{param.key}"] = axis
    if scenario.is_explicit:
        options["scenario.self_weight"] = EXPLICIT_SELF_WEIGHT
    else:
        topology = TOPOLOGIES.get(scenario.topology)
        options[TOPOLOGY_PATH] = topology_parameter()
        for param in topology.parameters:
            axis = _as_axis(param, topology.parameters, scenario.topology_params)
            if axis is not None:
                options[f"topology_params.{param.key}"] = axis
        options["scenario.n_agents"] = SCENARIO_PARAMETERS["n_agents"]
        options["scenario.weighting"] = WEIGHTING_PARAMETER
        options["scenario.self_weight"] = SCENARIO_PARAMETERS["self_weight"]
        for group in (*model.roles, *model.traits()):
            if group != REGULAR:
                options[f"composition.{group}"] = composition_parameter(group)
                options[f"placement.{group}"] = placement_parameter(group)
    options["scenario.steps"] = SCENARIO_PARAMETERS["steps"]
    order = list(SECTIONS)
    return dict(sorted(options.items(), key=lambda item: order.index(sweep_section(*item))))


def check_axes(axes: Sequence[SweepAxis]) -> None:
    """Raise ``ValueError`` if the axes cannot be varied together."""
    paths = [axis.path for axis in axes]
    if len(set(paths)) < len(paths):
        raise ValueError("Choose two different parameters.")
    if TOPOLOGY_PATH in paths and any(p.startswith("topology_params.") for p in paths):
        raise ValueError("A topology setting cannot vary together with the topology, since each "
                         "topology has its own settings.")


def run_sweep(
    base: Scenario,
    axes: Sequence[SweepAxis],
    seeds: Sequence[int],
    groups: Sequence[str] = (ALL_UPDATING,),
    should_stop: StopCheck = never_stop,
) -> pd.DataFrame:
    """One row per (grid point, seed, group) with every applicable metric.

    Invalid combinations (e.g. role shares above 100%) yield NaN metrics and an
    ``error`` message instead of aborting the sweep. ``should_stop`` cancels the
    whole sweep (see ``simulate``).
    """
    check_axes(axes)
    grid = list(itertools.product(*(axis.values for axis in axes)))
    if len(grid) * len(seeds) > MAX_RUNS:
        raise ValueError(f"A sweep is limited to {MAX_RUNS} simulations. Reduce the points or the seeds.")
    rows = []
    for point in grid:
        scenario = base
        for axis, value in zip(axes, point):
            scenario = scenario.with_value(axis.path, value)
        for seed in seeds:
            labels = {axis.path: value for axis, value in zip(axes, point)} | {"seed": int(seed)}
            try:
                result = simulate(scenario.replace(seed=int(seed)), SWEEP_FRAMES, should_stop)
            except ValueError as error:
                rows.extend(labels | {"group": g, "error": str(error)} for g in groups)
                continue
            for group in groups:
                if select_agents(result, group).size:
                    rows.append(labels | {"group": group, "error": ""} | summarize(result, group))
    return pd.DataFrame(rows)
