"""Validation of scenarios that come from outside the program (e.g. a saved file).

Every value is checked against what the corresponding control accepts, so an
invalid value is reported with a readable reason instead of being clipped.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from .distributions import DistributionPlan, custom_plans
from .models import MODELS, OpinionModel
from .network import TOPOLOGIES, WEIGHTINGS
from .parameters import check_values, required_number, resolve
from .population import PLACEMENTS, Population
from .registry import Registry
from .roles import GROUP_ORDER, ROLES, TRAITS
from .scenario import SCENARIO_PARAMETERS, Scenario, build_population, composition_parameter


def _known(registry: Registry, key: Any, what: str):
    """Entry ``key`` of ``registry``, or ``ValueError`` listing the available keys."""
    if not isinstance(key, str) or key not in registry:
        available = ", ".join(registry.keys())
        raise ValueError(f"Unknown {what} '{key}'. Available: {available}.")
    return registry.get(key)


def validate_scenario(scenario: Scenario) -> Scenario:
    """Check a scenario read from a file field by field; raise ``ValueError`` with a readable reason."""
    model = _known(MODELS, scenario.model, "model")
    topology = _known(TOPOLOGIES, scenario.topology, "topology")
    if scenario.weighting not in WEIGHTINGS:
        raise ValueError(f"Unknown trust weighting '{scenario.weighting}'. Available: {', '.join(WEIGHTINGS)}.")
    check_values(model.parameters, scenario.model_params, "model")
    context = resolve(model.parameters, scenario.model_params)
    for param in model.parameters:  # agent groups, also when their Custom choice is not selected
        value = scenario.model_params.get(param.key) if param.kind == "distribution" else None
        if value is not None:
            try:
                DistributionPlan.from_value(value, param, context)
            except ValueError as error:
                raise ValueError(f"{param.label}: {error}") from None
    check_values(topology.parameters, scenario.topology_params, "topology")
    if not isinstance(scenario.composition, Mapping) or not isinstance(scenario.placement, Mapping):
        raise ValueError("composition and placement must be JSON objects.")
    composition = {}
    for role, share in scenario.composition.items():
        if role not in GROUP_ORDER:
            raise ValueError(f"Unknown role '{role}' in the composition.")
        composition[role] = required_number(share, composition_parameter(role))
    for role, place in scenario.placement.items():
        if role not in GROUP_ORDER or place not in PLACEMENTS:
            raise ValueError(f"Unknown placement '{place}' for role '{role}'.")
    _check_traits(scenario)
    scenario = scenario.replace(
        composition=composition,
        self_weight=float(required_number(scenario.self_weight, SCENARIO_PARAMETERS["self_weight"])),
        steps=required_number(scenario.steps, SCENARIO_PARAMETERS["steps"]),
        seed=required_number(scenario.seed, SCENARIO_PARAMETERS["seed"]),
    )
    if scenario.network is not None:
        network = scenario.network
        weights = [w for _, _, w in network.edges] + list(network.self_weights)
        if not all(math.isfinite(w) and w >= 0 for w in weights):
            raise ValueError("Trust weights and self-confidences must be finite numbers ≥ 0.")
        scenario = scenario.replace(n_agents=network.n_agents)
    else:
        scenario = scenario.replace(n_agents=required_number(scenario.n_agents, SCENARIO_PARAMETERS["n_agents"]))
    for agent, value in scenario.initial_opinions.items():
        if not 0 <= agent < scenario.n_agents:
            raise ValueError(f"An initial opinion is given for agent {agent}, but the network has "
                             f"{scenario.n_agents} agents.")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"The initial opinion of agent {agent} is {value:g}; it must lie in [0, 1].")
        if model.observable_kind == "belief" and value in (0.0, 1.0):
            raise ValueError(f"The initial belief in θ* of agent {agent} is {value:g}; in learning "
                             "models it must lie strictly between 0 and 1.")
    for key, plan in custom_plans(model.parameters, context).items():
        try:
            plan.check_agents(range(scenario.n_agents))
        except ValueError as error:
            label = next(p.label for p in model.parameters if p.key == key)
            raise ValueError(f"{label}: {error}") from None
    population = build_population(scenario, model.roles, model.traits())  # roles, composition, topology
    _check_local_values(scenario, population, model, context)
    return scenario


def _check_traits(scenario: Scenario) -> None:
    """Traits of an explicit network: known keys, lists of existing agents."""
    if not isinstance(scenario.traits, Mapping):
        raise ValueError("traits must be a JSON object.")
    for trait, agents in scenario.traits.items():
        if trait not in TRAITS:
            raise ValueError(f"Unknown trait '{trait}'. Available: {', '.join(TRAITS)}.")
        n = scenario.network.n_agents if scenario.network else 0
        if any(not 0 <= agent < n for agent in agents):
            raise ValueError(f"{TRAITS[trait].label}: every agent must be in the network.")


def _check_local(model: type[OpinionModel], values: Any, role: str | None,
                 context: Mapping[str, Any], where: str) -> None:
    """Values set on one agent (of ``role``) or one tie (``role`` None) that ``model`` uses."""
    if not isinstance(values, Mapping):
        raise ValueError(f"The values set on {where} must be a JSON object.")
    allowed = {p.key: p for p in model.local_parameters_for(role)}
    for key, value in values.items():
        if key not in allowed:
            raise ValueError(f"'{key}' cannot be set on {where} in this model.")
        try:
            allowed[key].check(value, context)
        except ValueError as error:
            raise ValueError(f"{where[0].upper()}{where[1:]}: {error}") from None


def _check_local_values(scenario: Scenario, population: Population, model: type[OpinionModel],
                        context: Mapping[str, Any]) -> None:
    """Values set on single agents and ties: on existing ones, used by the model, in range."""
    for agent, values in scenario.agent_params.items():
        if not 0 <= agent < population.n_agents:
            raise ValueError(f"Values are set on agent {agent}, but the network has "
                             f"{population.n_agents} agents.")
        role = population.roles[agent]
        _check_local(model, values, role, context, f"agent {agent} ({ROLES[role].label.lower()})")
    ties = {(u, v) for u, v, _ in population.network.edges}
    for (u, v), values in scenario.tie_params.items():
        if (u, v) not in ties:
            raise ValueError(f"Values are set on the tie {u} → {v}, which is not in the network.")
        _check_local(model, values, None, context, f"the tie {u} → {v}")
