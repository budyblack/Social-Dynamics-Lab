"""Assignment of agent roles and traits onto a network."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .channels import Channel
from .network import Network
from .randomness import ROLES as ROLES_STREAM
from .randomness import Streams
from .roles import ASSIGNMENT_ORDER, REGULAR, ROLES, TRAITS

PLACEMENTS: dict[str, str] = {
    "random": "Random",
    "hubs": "Hubs (most listeners)",
    "periphery": "Periphery (fewest)",
}
PLACEMENT_HELP = (
    "Hubs and periphery are ranked by number of listeners: how many agents listen to the agent "
    "through a tie of positive weight (unweighted out-degree; the size of the trust weights is "
    "ignored). Equal ranks are broken at random."
)


@dataclass
class Population:
    """A network together with the role and traits of every agent.

    ``network`` holds the drawn ties; ``channel_network`` gives the ties a channel uses.
    ``traits`` maps each trait to a boolean mask over agents (absent: nobody has it).
    ``agent_params`` and ``tie_params`` hold the local parameter values set on single
    agents (by index) and ties (by ``(source, target)``).
    """

    network: Network
    roles: np.ndarray
    initial_opinions: dict[int, float]
    agent_params: dict[int, dict[str, Any]] = field(default_factory=dict)
    tie_params: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)
    traits: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n_agents(self) -> int:
        return self.network.n_agents

    def mask(self, group: str) -> np.ndarray:
        """Agents with role or trait ``group``."""
        if group in TRAITS:
            return self.traits.get(group, np.zeros(self.n_agents, dtype=bool))
        return self.roles == group

    def trait_agents(self) -> dict[str, list[int]]:
        """Agent indices holding each trait (the form an explicit scenario stores)."""
        return {trait: np.flatnonzero(mask).tolist() for trait, mask in self.traits.items()}

    def stubborn_in(self, channel: Channel) -> np.ndarray:
        return self.mask(channel.stubborn)

    def channel_network(self, channel: Channel) -> Network:
        """The drawn network without the ties agents stubborn in ``channel`` listen through."""
        return self.network.without_listening(self.stubborn_in(channel))

    def groups(self) -> dict[str, np.ndarray]:
        """Agent indices per role, for roles that are present."""
        return {
            role: np.flatnonzero(self.roles == role)
            for role in ROLES
            if np.any(self.roles == role)
        }


def share_to_count(n_agents: int, share: float) -> int:
    """Shares are rounded to the nearest whole agent, halves rounded up (5% of 50 -> 3)."""
    return math.floor(round(n_agents * float(share), 9) + 0.5)  # round(., 9) drops float noise


def role_counts(n_agents: int, composition: Mapping[str, float], allowed: Iterable[str]) -> dict[str, int]:
    """Number of agents per non-regular role, from population shares.

    Each share is rounded to the nearest whole agent (halves up). Raises
    ``ValueError`` if the counts exceed the population; the UI should call this
    same function to validate a composition. Traits are not counted: they go on top of roles.
    """
    allowed = set(allowed)
    counts = {
        role: share_to_count(n_agents, composition.get(role, 0.0))
        for role in ASSIGNMENT_ORDER
        if role in allowed
    }
    if sum(counts.values()) > n_agents:
        raise ValueError("The role fractions add up to more than the whole population.")
    return counts


def _priority(network: Network, placement: str, rng: np.random.Generator) -> np.ndarray:
    """Agent order in which a role is handed out; a random key per agent breaks ties."""
    if placement not in PLACEMENTS:
        raise ValueError(f"Unknown placement '{placement}'.")
    tie_break = np.argsort(rng.random(network.n_agents), kind="stable")
    if placement == "random":
        return tie_break
    audience = network.audience_sizes()[tie_break]
    order = np.argsort(-audience if placement == "hubs" else audience, kind="stable")
    return tie_break[order]


def assign_roles(
    network: Network,
    composition: Mapping[str, float],
    placement: Mapping[str, str],
    streams: Streams,
    allowed: Iterable[str],
) -> np.ndarray:
    """Assign roles by fraction; each role takes the free agents first in its placement order."""
    counts = role_counts(network.n_agents, composition, allowed)
    roles = np.full(network.n_agents, REGULAR, dtype=object)
    for role in ASSIGNMENT_ORDER:
        if counts.get(role):
            _place(network, roles, role, counts[role], placement.get(role, "random"), streams)
    return roles


def assign_traits(
    network: Network,
    composition: Mapping[str, float],
    placement: Mapping[str, str],
    streams: Streams,
    traits: Iterable[str],
) -> dict[str, np.ndarray]:
    """Mask per trait: each takes its share of agents, of any role, in its placement order."""
    return {trait: place_trait(network, trait, composition.get(trait, 0.0),
                               placement.get(trait, "random"), streams)
            for trait in traits}


def place_trait(network: Network, trait: str, share: float, placement: str,
                streams: Streams) -> np.ndarray:
    """Mask of the agents given ``trait``: the first of its placement order."""
    count = share_to_count(network.n_agents, share)
    if count > network.n_agents:
        raise ValueError(f"{TRAITS[trait].label}: the share is more than the whole population.")
    mask = np.zeros(network.n_agents, dtype=bool)
    mask[_priority(network, placement, streams.get(ROLES_STREAM, trait))[:count]] = True
    return mask


def reassign_role(
    network: Network,
    roles: Sequence[str],
    role: str,
    share: float,
    placement: str,
    streams: Streams,
) -> np.ndarray:
    """Place one role again among the regular agents, leaving the other roles as they are."""
    if role == REGULAR or role not in ROLES:
        raise ValueError(f"Cannot place the role '{role}'.")
    updated = np.array(roles, dtype=object)
    updated[updated == role] = REGULAR
    count = share_to_count(network.n_agents, share)
    if count:
        _place(network, updated, role, count, placement, streams)
    return updated


def _place(network: Network, roles: np.ndarray, role: str, count: int, placement: str,
           streams: Streams) -> None:
    """Give ``role`` to ``count`` regular agents, in place, following the placement order."""
    order = _priority(network, placement, streams.get(ROLES_STREAM, role))
    free = order[roles[order] == REGULAR]
    if count > free.size:
        raise ValueError(
            f"{ROLES[role].label} agents: {count} are needed but only {free.size} agents are regular."
        )
    roles[free[:count]] = role
