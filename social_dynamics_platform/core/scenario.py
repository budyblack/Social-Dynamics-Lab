"""Scenario: a complete, serialisable description of one simulation.

A scenario either *generates* its network (topology + composition, so it can be
re-sampled for sweeps) or carries an *explicit* network edited by the user.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .network import Network, generate_network
from .parameters import Parameter
from .population import (
    PLACEMENT_HELP,
    PLACEMENTS,
    Population,
    assign_roles,
    assign_traits,
)
from .randomness import Streams
from .roles import GROUPS, REGULAR, TRAITS

MAX_STEPS = 5000  # longest run accepted by ``simulate`` (and the "steps" control)

SCENARIO_PARAMETERS: dict[str, Parameter] = {
    p.key: p
    for p in (
        Parameter("n_agents", "Number of agents", "int", 30, symbol="n", minimum=2, maximum=500,
                  step=1, help="Size of the population."),
        Parameter("self_weight", "Self-confidence", "float", 1.0, symbol="s", minimum=0.0,
                  maximum=5.0, step=0.1,
                  hint="Weight of an agent's own opinion, on the same scale as trust weights.",
                  help="Unnormalised weight s of an agent's own opinion, on the same scale as trust "
                       "weights. The effective self-weight is w_ii = s / (s + sum of the agent's "
                       "incoming trust weights): with equal trust (weight 1 per tie), s = 2 makes the "
                       "agent's own opinion count as much as two neighbours. An agent with no incoming "
                       "ties gets w_ii = 1 whatever s (in learning models it still updates on its "
                       "own signals)."),
        Parameter("steps", "Time steps", "int", 200, symbol="T", minimum=1, maximum=MAX_STEPS,
                  step=1, help="How many update rounds are simulated."),
        Parameter("seed", "Random seed", "int", 0, minimum=0, maximum=10**6, step=1,
                  hint="Same seed, same run: results are reproducible.",
                  help="Same seed, same run: results are reproducible. Each source of randomness "
                       "(ties, trust weights, role placement, initial opinions, events during the "
                       "run) has its own draws from the seed, so changing one setting redraws only "
                       "what it controls. For example, switching to heterogeneous trust keeps the "
                       "ties, the roles and the initial opinions. A new topology or number of agents "
                       "gives new ties."),
    )
}


def composition_parameter(group: str) -> Parameter:
    """Population share of a role or trait, as a sweepable parameter."""
    on_top = " Agents of any role can have it." if group in TRAITS else ""
    return Parameter(
        group, f"Share of {GROUPS[group].label.lower()} agents", "float", 0.0,
        minimum=0.0, maximum=1.0, step=0.01,
        hint="Fraction of the population, rounded to whole agents.",
        help=f"{GROUPS[group].description} The share is rounded to the nearest whole agent "
             f"(halves up).{on_top}",
    )


def placement_parameter(group: str) -> Parameter:
    """Where agents of a role or trait are placed in the network, as a sweepable choice."""
    return Parameter(
        group, f"Placement of {GROUPS[group].label.lower()} agents", "choice", "random",
        section="agents", choices=tuple(PLACEMENTS.items()),
        hint="Which agents receive it: at random, the hubs or the periphery.",
        help=f"Which agents receive it: at random, the hubs or the periphery. {PLACEMENT_HELP}",
    )


@dataclass
class Scenario:
    model: str
    model_params: dict[str, Any] = field(default_factory=dict)
    topology: str = "small_world"
    topology_params: dict[str, Any] = field(default_factory=dict)
    n_agents: int = 30
    weighting: str = "equal"
    self_weight: float = 1.0
    composition: dict[str, float] = field(default_factory=dict)
    placement: dict[str, str] = field(default_factory=dict)
    steps: int = 200
    seed: int = 0
    network: Network | None = None
    roles: list[str] | None = None
    initial_opinions: dict[int, float] = field(default_factory=dict)
    # Local parameter values set by hand: per agent index, and per tie (source, target).
    agent_params: dict[int, dict[str, Any]] = field(default_factory=dict)
    tie_params: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)
    # Explicit network only: agent indices holding each trait.
    traits: dict[str, list[int]] = field(default_factory=dict)

    @property
    def is_explicit(self) -> bool:
        return self.network is not None

    @property
    def streams(self) -> Streams:
        """Named random streams of this run."""
        return Streams(self.seed)

    def replace(self, **changes: Any) -> Scenario:
        return dataclasses.replace(self, **changes)

    def with_value(self, path: str, value: Any) -> Scenario:
        """Copy with one value changed, addressed as ``section.key`` (see ``sweep``).

        On an explicit network, ``scenario.self_weight`` sets the self-confidence of every
        agent, replacing the values set on single agents.
        """
        section, _, key = path.partition(".")
        if section in ("model_params", "topology_params", "composition", "placement"):
            return self.replace(**{section: {**getattr(self, section), key: value}})
        if path == "scenario.self_weight" and self.is_explicit:
            network = dataclasses.replace(self.network, self_weights=[float(value)] * self.network.n_agents)
            return self.replace(self_weight=value, network=network)
        if section == "scenario" and hasattr(self, key):
            return self.replace(**{key: value})
        raise KeyError(f"Cannot address scenario path '{path}'.")

    def to_dict(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)
        data["network"] = self.network.to_dict() if self.network else None
        data["initial_opinions"] = {str(k): v for k, v in self.initial_opinions.items()}
        data["agent_params"] = {str(k): dict(v) for k, v in self.agent_params.items()}
        data["tie_params"] = [[u, v, dict(values)] for (u, v), values in self.tie_params.items()]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Scenario:
        known = {f.name for f in dataclasses.fields(cls)}
        values = {k: v for k, v in data.items() if k in known}
        if values.get("network"):
            values["network"] = Network.from_dict(values["network"])
        values["initial_opinions"] = {
            int(k): float(v) for k, v in (values.get("initial_opinions") or {}).items()
        }
        values["agent_params"] = {int(k): dict(v) for k, v in (values.get("agent_params") or {}).items()}
        values["tie_params"] = {(int(u), int(v)): dict(p) for u, v, p in values.get("tie_params") or []}
        values["traits"] = {str(k): [int(i) for i in v] for k, v in (values.get("traits") or {}).items()}
        return cls(**values)


def _trait_masks(traits: dict[str, list[int]], n: int, allowed: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Mask per allowed trait from agent indices; others are ignored."""
    masks = {}
    for trait in allowed:
        mask = np.zeros(n, dtype=bool)
        agents = [i for i in traits.get(trait, []) if 0 <= i < n]
        mask[agents] = True
        masks[trait] = mask
    return masks


def build_population(scenario: Scenario, allowed_roles: tuple[str, ...],
                     allowed_traits: tuple[str, ...] = ()) -> Population:
    """Materialise the network, roles and traits described by ``scenario``."""
    if scenario.is_explicit:
        network = scenario.network
        roles = np.array(scenario.roles or [REGULAR] * network.n_agents, dtype=object)
        if roles.size != network.n_agents:
            raise ValueError("The role list must have one entry per agent.")
        unsupported = set(roles) - set(allowed_roles)
        if unsupported:
            raise ValueError(f"Roles not supported by this model: {', '.join(sorted(unsupported))}.")
        traits = _trait_masks(scenario.traits, network.n_agents, allowed_traits)
    else:
        streams = scenario.streams
        network = generate_network(
            scenario.topology, scenario.n_agents, scenario.topology_params, streams,
            scenario.weighting, scenario.self_weight,
        )
        roles = assign_roles(network, scenario.composition, scenario.placement, streams, allowed_roles)
        traits = assign_traits(network, scenario.composition, scenario.placement, streams, allowed_traits)
    n, ties = network.n_agents, {(u, v) for u, v, _ in network.edges}
    return Population(
        network=network, roles=roles,
        initial_opinions={i: v for i, v in scenario.initial_opinions.items() if 0 <= i < n},
        agent_params={i: v for i, v in scenario.agent_params.items() if 0 <= i < n},
        tie_params={pair: v for pair, v in scenario.tie_params.items() if pair in ties},
        traits=traits,
    )
