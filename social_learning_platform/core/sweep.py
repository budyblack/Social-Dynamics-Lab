"""Parameter sweeps: re-run a scenario over a grid of values and seeds."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import pandas as pd

from .metrics import ALL_UPDATING, select_agents, summarize
from .models import MODELS
from .network import TOPOLOGIES
from .parameters import Parameter
from .roles import REGULAR
from .scenario import SCENARIO_PARAMETERS, Scenario, composition_parameter
from .simulation import simulate

MAX_RUNS = 3000
SWEEP_FRAMES = 200


@dataclass(frozen=True)
class SweepAxis:
    path: str
    parameter: Parameter
    values: tuple

    @classmethod
    def linspace(cls, path: str, parameter: Parameter, low: float, high: float, points: int) -> SweepAxis:
        """Up to ``points`` evenly spaced values in ``[low, high]`` (clipped to the parameter range).

        Values are snapped to the parameter's grid (``minimum + j * step``) and clipped
        to its range, so the axis only shows values that are actually simulated;
        duplicates created by snapping are dropped (order kept), so the axis may
        have fewer than ``points`` values.
        """
        low, high = (_clip(float(v), parameter) for v in (low, high))
        raw = np.linspace(low, high, max(2, int(points)))
        values = dict.fromkeys(parameter.coerce(snap(v, parameter)) for v in raw)
        return cls(path, parameter, tuple(values))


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


def sweepable_parameters(scenario: Scenario) -> dict[str, Parameter]:
    """Numeric parameters addressable by ``Scenario.with_value``, keyed by path."""
    model = MODELS.get(scenario.model)
    options = {f"model_params.{p.key}": p for p in model.parameters if p.is_numeric}
    options["scenario.steps"] = SCENARIO_PARAMETERS["steps"]
    if not scenario.is_explicit:
        topology = TOPOLOGIES.get(scenario.topology)
        options["scenario.n_agents"] = SCENARIO_PARAMETERS["n_agents"]
        options["scenario.self_weight"] = SCENARIO_PARAMETERS["self_weight"]
        options.update({f"topology_params.{p.key}": p for p in topology.parameters if p.is_numeric})
        options.update({
            f"composition.{role}": composition_parameter(role)
            for role in model.roles if role != REGULAR
        })
    return options


def run_sweep(
    base: Scenario,
    axes: Sequence[SweepAxis],
    seeds: Sequence[int],
    groups: Sequence[str] = (ALL_UPDATING,),
) -> pd.DataFrame:
    """One row per (grid point, seed, group) with every applicable metric.

    Invalid combinations (e.g. role shares above 100%) yield NaN metrics and an
    ``error`` message instead of aborting the sweep.
    """
    grid = list(itertools.product(*(axis.values for axis in axes)))
    if len(grid) * len(seeds) > MAX_RUNS:
        raise ValueError(f"A sweep is limited to {MAX_RUNS} simulations; reduce points or seeds.")
    rows = []
    for point in grid:
        scenario = base
        for axis, value in zip(axes, point):
            scenario = scenario.with_value(axis.path, value)
        for seed in seeds:
            labels = {axis.path: value for axis, value in zip(axes, point)} | {"seed": int(seed)}
            try:
                result = simulate(scenario.replace(seed=int(seed)), max_frames=SWEEP_FRAMES)
            except ValueError as error:
                rows.extend(labels | {"group": g, "error": str(error)} for g in groups)
                continue
            for group in groups:
                if select_agents(result, group).size:
                    rows.append(labels | {"group": group, "error": ""} | summarize(result, group))
    return pd.DataFrame(rows)
