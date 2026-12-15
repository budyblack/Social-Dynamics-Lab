"""Compare the panel settings with a hand-edited canvas and apply the applicable ones.

Applicable settings (trust, self-confidence, roles, traits) change values on the drawn network.
Structural settings (topology, its parameters, number of agents) need a regenerate.
The seed is not compared: on an edited canvas it only affects the run.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ....core.network import trust_weights
from ....core.population import place_trait, reassign_role
from ....core.roles import ASSIGNMENT_ORDER, GROUP_ORDER, GROUPS, TRAITS
from ....core.scenario import Scenario
from ... import cyto

WEIGHTING, SELF_WEIGHT, ROLE = "weighting", "self_weight", "role"
ROLE_PARTS = ("composition", "placement")
STRUCTURAL = {"topology": "Topology", "topology_params": "Topology parameters",
              "n_agents": "Number of agents"}

BUILT, DRAWN, EDITED, PENDING = "built", "drawn", "edited", "pending"
STATUS_COLORS = {BUILT: None, DRAWN: None, EDITED: "secondary", PENDING: "warning"}  # Bootstrap alert colours


@dataclass(frozen=True)
class Change:
    """An applicable setting: ``weighting``, ``self_weight`` or one ``role`` (or trait)."""

    setting: str
    role: str | None = None

    @property
    def label(self) -> str:
        if self.setting == WEIGHTING:
            return "trust between agents"
        if self.setting == SELF_WEIGHT:
            return "self-confidence"
        return f"{GROUPS[self.role].label.lower()} agents"


def pending_changes(current: Mapping[str, Any], canvas: Mapping[str, Any] | None,
                    allowed_groups: Iterable[str]) -> tuple[list[Change], list[str]]:
    """Applicable changes and structural setting keys that differ from the canvas signature.

    ``allowed_groups``: the roles and traits of the model.
    """
    if not canvas:
        return [], []
    structural = [key for key in STRUCTURAL if current[key] != canvas.get(key)]
    if "topology" in structural and "topology_params" in structural:
        structural.remove("topology_params")
    applicable = [Change(key) for key in (WEIGHTING, SELF_WEIGHT) if current[key] != canvas.get(key)]
    allowed = set(allowed_groups)
    old = {part: canvas.get(part) or {} for part in ROLE_PARTS}
    for role in GROUP_ORDER:
        share = current["composition"].get(role)
        moved = current["placement"].get(role) != old["placement"].get(role)
        # A new placement with share 0 places nobody.
        if role in allowed and (share != old["composition"].get(role) or (moved and share)):
            applicable.append(Change(ROLE, role))
    return applicable, structural


def apply_changes(elements: cyto.Elements, scenario: Scenario, changes: Iterable[Change]) -> cyto.Elements:
    """Set the changed values from ``scenario`` on the canvas, keeping everything else."""
    changes = set(changes)
    network, roles, _, _ = cyto.from_elements(elements)
    streams = scenario.streams
    if Change(WEIGHTING) in changes:
        ties = [(u, v) for u, v, _ in network.edges]
        weights = trust_weights(ties, network.n_agents, scenario.weighting, streams)
        network = dataclasses.replace(
            network, edges=[(u, v, float(w)) for (u, v), w in zip(ties, weights, strict=True)])
    if Change(SELF_WEIGHT) in changes:
        network = dataclasses.replace(network, self_weights=[float(scenario.self_weight)] * network.n_agents)
    for role in ASSIGNMENT_ORDER:
        if Change(ROLE, role) in changes:
            roles = list(reassign_role(network, roles, role, scenario.composition.get(role, 0.0),
                                       scenario.placement.get(role) or "random", streams))
    traits = {trait: place_trait(network, trait, scenario.composition.get(trait, 0.0),
                                 scenario.placement.get(trait) or "random", streams)
              for trait in TRAITS if Change(ROLE, trait) in changes}
    return cyto.with_network_values(elements, network, roles, traits)


def applied_signature(canvas: Mapping[str, Any], current: Mapping[str, Any],
                      changes: Iterable[Change]) -> dict[str, Any]:
    """Canvas signature after applying ``changes``."""
    signature = {**canvas, **{part: dict(canvas.get(part) or {}) for part in ROLE_PARTS}}
    for change in changes:
        if change.setting == ROLE:
            for part in ROLE_PARTS:
                signature[part][change.role] = current[part].get(change.role)
        else:
            signature[change.setting] = current[change.setting]
    return signature


def status(edited: bool, applicable: Sequence[Change] = (),
           structural: Sequence[str] = (), drawn: bool = False) -> tuple[str, str]:
    """State and text of the status bar above the canvas.

    ``drawn``: the canvas is still the network drawn for a guided example.
    """
    if not edited:
        return BUILT, ("Built from the Scenario settings: changing the network, the agents or the "
                       "seed rebuilds it.")
    if drawn and not applicable and not structural:
        return DRAWN, ("Built from the Scenario settings, then edited in the inspector for this "
                       "example. Changes to the network or agent settings are listed here before "
                       "they are applied to it.")
    if not applicable and not structural:
        return EDITED, ("Edited by hand: 'Scenario' changes to the network or agent settings are no longer "
                        "applied automatically.")
    parts = []
    if applicable:
        parts.append(f"Not applied yet: {', '.join(c.label for c in applicable)}. 'Apply changes' sets "
                     "them on the network as drawn, overwriting any of these values set by hand, "
                     "and keeps your other edits.")
    if structural:
        names = ", ".join(STRUCTURAL[k].lower() for k in structural)
        parts.append(f"Not applicable to a hand-edited network: {names} (they define the ties). "
                     "Regenerate builds a new network and discards your edits.")
    return PENDING, " ".join(parts)
