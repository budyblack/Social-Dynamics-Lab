"""Channels: what agents exchange over a network (opinions, beliefs, interpretations).

Each model exchanges one or more channels, each over its own network built from the
drawn ties. An agent stubborn in a channel is still heard there but listens to nobody,
so that channel's network drops the ties it listens through.
"""

from __future__ import annotations

from dataclasses import dataclass

from .roles import STUBBORN, STUBBORN_INTERPRETATIONS


@dataclass(frozen=True)
class Channel:
    key: str
    label: str
    network: str  # name of the channel's network
    stubborn: str  # role (first channel) or trait of the agents stubborn in it


OPINIONS = Channel("opinions", "Opinions", "Influence network", STUBBORN)
BELIEFS = Channel("beliefs", "Beliefs", "Belief network A", STUBBORN)
INTERPRETATIONS = Channel("interpretations", "Interpretations", "Interpretation network A′",
                          STUBBORN_INTERPRETATIONS)
