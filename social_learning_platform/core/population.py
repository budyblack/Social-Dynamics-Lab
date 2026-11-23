"""Assignment of agent roles onto a network."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from .network import Network
from .roles import ASSIGNMENT_ORDER, REGULAR, ROLES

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
    """A network together with the role of every agent."""

    network: Network
    roles: np.ndarray
    initial_opinions: dict[int, float]

    @property
    def n_agents(self) -> int:
        return self.network.n_agents

    def influence_matrix(self) -> np.ndarray:
        return self.network.influence_matrix()

    def mask(self, role: str) -> np.ndarray:
        return self.roles == role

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
    same function to validate a composition.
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
    """Agent order in which special roles are handed out."""
    if placement not in PLACEMENTS:
        raise ValueError(f"Unknown placement '{placement}'.")
    tie_break = rng.permutation(network.n_agents)
    if placement == "random":
        return tie_break
    audience = network.audience_sizes()[tie_break]
    order = np.argsort(-audience if placement == "hubs" else audience, kind="stable")
    return tie_break[order]


def assign_roles(
    network: Network,
    composition: Mapping[str, float],
    placement: Mapping[str, str],
    rng: np.random.Generator,
    allowed: Iterable[str],
) -> np.ndarray:
    """Assign roles by fraction; each role takes the free agents first in its placement order."""
    counts = role_counts(network.n_agents, composition, allowed)
    roles = np.full(network.n_agents, REGULAR, dtype=object)
    for role in ASSIGNMENT_ORDER:
        if not counts.get(role):
            continue
        order = _priority(network, placement.get(role, "random"), rng)
        free = order[roles[order] == REGULAR]
        roles[free[: counts[role]]] = role
    return roles
