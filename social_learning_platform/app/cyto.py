"""Conversion between core networks and Cytoscape elements, plus editing operations.

Editing operations are pure functions ``elements -> elements`` so that the
network-editor callback is a thin dispatcher.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import networkx as nx
import numpy as np

from ..core.network import Network
from ..core.roles import REGULAR, STUBBORN, TRAITS
from .theme import EDGE, ROLE_COLORS, TEXT_PRIMARY, TEXT_SECONDARY

Elements = list[dict[str, Any]]
# Agent whose role the current model lacks: the role is kept here and restored later.
# Every node always carries this key (None when unused): Cytoscape merges new node data
# into an existing node with the same id, so a key that is left out would survive.
HELD_ROLE = "held_role"
# Local parameter values set in the inspector, {key: value}; always present, like HELD_ROLE.
# Values the current model does not use are kept for when a model that uses them is selected.
LOCAL = "local"
# Every node also holds one boolean per trait (key: the trait), kept when a model lacks it.
CANVAS_SCALE = 260.0
DENSE_EDGE_COUNT = 1500
LABEL_NODE_LIMIT = 60

LAYOUTS: dict[str, str] = {
    "spring": "Force-directed",
    "circle": "Circle",
    "concentric": "Hubs in the centre",
    "grid": "Grid",
}


def is_node(element: Mapping[str, Any]) -> bool:
    return "source" not in element["data"]


def nodes(elements: Elements) -> list[dict[str, Any]]:
    return [e for e in elements if is_node(e)]


def edges(elements: Elements) -> list[dict[str, Any]]:
    return [e for e in elements if not is_node(e)]


def compute_positions(network: Network, layout: str) -> dict[int, tuple[float, float]]:
    """Node coordinates in canvas pixels for a named layout."""
    n = network.n_agents
    graph = network.to_digraph().to_undirected()
    if layout == "circle":
        raw = nx.circular_layout(graph)
    elif layout == "grid":
        # Same shape as core.network._grid: floor(sqrt(n)) rows, filled row by row.
        rows = max(1, int(np.floor(np.sqrt(n))))
        cols = int(np.ceil(n / rows))
        spacing = 2 / max(1, cols - 1, rows - 1)
        raw = {i: (i % cols * spacing - 1, 1 - i // cols * spacing) for i in range(n)}
    elif layout == "concentric":
        order = np.argsort(-network.audience_sizes(), kind="stable")
        shells = [list(order[: max(1, n // 10)]), list(order[max(1, n // 10):])]
        raw = nx.shell_layout(graph, nlist=[s for s in shells if s])
    else:
        # Unweighted: positions depend only on the ties.
        raw = nx.spring_layout(graph, seed=0, k=1.5 / np.sqrt(max(1, n)), iterations=80, weight=None)
    return {int(i): (float(x) * CANVAS_SCALE, float(-y) * CANVAS_SCALE) for i, (x, y) in raw.items()}


def to_elements(
    network: Network,
    roles: list[str],
    positions: Mapping[int, tuple[float, float]],
    initial_opinions: Mapping[int, float] | None = None,
    agent_params: Mapping[int, dict[str, Any]] | None = None,
    tie_params: Mapping[tuple[int, int], dict[str, Any]] | None = None,
    traits: Mapping[str, Any] | None = None,
) -> Elements:
    """Elements of ``network``; ``traits`` maps a trait to a boolean mask over agents."""
    initial_opinions, agent_params, tie_params = initial_opinions or {}, agent_params or {}, tie_params or {}
    traits = traits or {}
    node_elements = [
        {
            "data": {
                "id": str(i), "label": str(i), "role": roles[i],
                "self_weight": network.self_weights[i],
                "initial": initial_opinions.get(i), HELD_ROLE: None,
                LOCAL: dict(agent_params.get(i, {})),
                **{trait: bool(trait in traits and traits[trait][i]) for trait in TRAITS},
            },
            "position": {"x": positions[i][0], "y": positions[i][1]},
        }
        for i in range(network.n_agents)
    ]
    edge_elements = [
        {"data": {"id": f"{u}>{v}", "source": str(u), "target": str(v), "weight": w,
                  LOCAL: dict(tie_params.get((u, v), {}))}}
        for u, v, w in network.edges
    ]
    return node_elements + edge_elements


def from_elements(elements: Elements) -> tuple[Network, list[str], dict[int, float], list[str]]:
    """Network, roles, initial-opinion overrides and node ids (in index order)."""
    node_list = nodes(elements)
    if not node_list:
        raise ValueError("The network is empty: add at least one agent.")
    index = {n["data"]["id"]: i for i, n in enumerate(node_list)}
    network = Network(
        n_agents=len(node_list),
        edges=[
            (index[e["data"]["source"]], index[e["data"]["target"]], float(e["data"]["weight"]))
            for e in edges(elements)
            if e["data"]["source"] in index and e["data"]["target"] in index
        ],
        self_weights=[float(n["data"].get("self_weight", 1.0)) for n in node_list],
    )
    roles = [n["data"].get("role", REGULAR) for n in node_list]
    initial = {
        i: float(n["data"]["initial"])
        for i, n in enumerate(node_list)
        if n["data"].get("initial") is not None
    }
    return network, roles, initial, list(index)


def trait_agents(elements: Elements, allowed: Iterable[str]) -> dict[str, list[int]]:
    """Agent indices (as in ``from_elements``) holding each allowed trait."""
    node_list = nodes(elements)
    return {trait: [i for i, n in enumerate(node_list) if n["data"].get(trait)] for trait in allowed}


def holds(data: Mapping[str, Any], group: str) -> bool:
    """Whether a node has role or trait ``group``."""
    return bool(data.get(group)) if group in TRAITS else data.get("role", REGULAR) == group


def ignored_edges(elements: Elements, stubborn: str) -> list[str]:
    """Ids of the ties whose listener holds role or trait ``stubborn``."""
    listeners = {n["data"]["id"] for n in nodes(elements) if holds(n["data"], stubborn)}
    return [e["data"]["id"] for e in edges(elements) if e["data"]["target"] in listeners]


def local_values(elements: Elements) -> tuple[dict[int, dict[str, Any]], dict[tuple[int, int], dict[str, Any]]]:
    """Values set on agents (by index, as in ``from_elements``) and on ties (by index pair)."""
    index = {n["data"]["id"]: i for i, n in enumerate(nodes(elements))}
    agents = {index[n["data"]["id"]]: dict(n["data"][LOCAL])
              for n in nodes(elements) if n["data"].get(LOCAL)}
    ties = {(index[e["data"]["source"]], index[e["data"]["target"]]): dict(e["data"][LOCAL])
            for e in edges(elements)
            if e["data"].get(LOCAL) and e["data"]["source"] in index and e["data"]["target"] in index}
    return agents, ties


def positions_of(elements: Elements) -> dict[int, tuple[float, float]]:
    return {
        i: (n["position"]["x"], n["position"]["y"])
        for i, n in enumerate(nodes(elements))
        if "position" in n
    }


def has_element(elements: Elements, element_id: str | None) -> bool:
    return element_id is not None and any(e["data"]["id"] == element_id for e in elements)


def add_node(elements: Elements, role: str, self_weight: float = 1.0) -> Elements:
    ids = [int(n["data"]["id"]) for n in nodes(elements) if n["data"]["id"].isdigit()]
    new_id = str(max(ids, default=-1) + 1)
    xs = [n["position"]["x"] for n in nodes(elements)] or [0.0]
    ys = [n["position"]["y"] for n in nodes(elements)] or [0.0]
    rng = np.random.default_rng(len(elements))
    position = {"x": float(rng.uniform(min(xs), max(xs) + 1)), "y": float(rng.uniform(min(ys), max(ys) + 1))}
    node = {"data": {"id": new_id, "label": new_id, "role": role,
                     "self_weight": float(self_weight), "initial": None,
                     HELD_ROLE: None, LOCAL: {}, **dict.fromkeys(TRAITS, False)},
            "position": position}
    return elements + [node]


def remove(elements: Elements, element_id: str) -> Elements:
    """Remove a node (with its ties) or a single tie."""
    return [
        e for e in elements
        if e["data"]["id"] != element_id
        and e["data"].get("source") != element_id
        and e["data"].get("target") != element_id
    ]


def add_edge(elements: Elements, source: str, target: str, mutual: bool, weight: float = 1.0,
             local: Mapping[str, Any] | None = None) -> Elements:
    existing = {e["data"]["id"] for e in edges(elements)}
    pairs = [(source, target), (target, source)] if mutual else [(source, target)]
    new = [
        {"data": {"id": f"{u}>{v}", "source": u, "target": v, "weight": weight, LOCAL: dict(local or {})}}
        for u, v in pairs
        if u != v and f"{u}>{v}" not in existing
    ]
    return elements + new


def reverse_edge(elements: Elements, edge_id: str) -> Elements:
    """Make the tie run the other way, keeping its weight and local values.

    If the opposite tie already exists (a two-way tie), the two directions swap
    their weights and local values instead, so no tie is ever lost.
    """
    by_id = {e["data"]["id"]: e for e in edges(elements)}
    edge = by_id.get(edge_id)
    if edge is None:
        return elements
    source, target = edge["data"]["source"], edge["data"]["target"]
    opposite = by_id.get(f"{target}>{source}")
    forward = {"weight": edge["data"]["weight"], LOCAL: edge["data"].get(LOCAL) or {}}
    if opposite is not None:
        backward = {"weight": opposite["data"]["weight"], LOCAL: opposite["data"].get(LOCAL) or {}}
        swapped = update_data(elements, edge_id, **backward)
        return update_data(swapped, opposite["data"]["id"], **forward)
    without = remove(elements, edge_id)
    return add_edge(without, target, source, mutual=False, weight=forward["weight"], local=forward[LOCAL])


def incoming_trust(elements: Elements, target: str, excluding: str | None = None) -> float:
    """Total trust weight the listener ``target`` gives to other agents (unnormalised).

    The tie from ``excluding`` is left out. Self-loops are ignored, as in
    ``Network.raw_matrix``: an agent's weight on itself is its self-confidence.
    """
    return sum(float(e["data"]["weight"]) for e in edges(elements)
               if e["data"]["target"] == target
               and e["data"]["source"] not in (target, excluding))


def other_trust(elements: Elements, source: str, target: str) -> float:
    """What the listener ``target`` weighs besides the tie from ``source`` (unnormalised).

    Its self-confidence plus its trust in every other agent: the denominator of the
    tie's normalised weight is this plus the tie's own trust weight.
    """
    node = next((n for n in nodes(elements) if n["data"]["id"] == target), None)
    own = float(node["data"].get("self_weight", 1.0)) if node else 0.0
    return own + incoming_trust(elements, target, excluding=source)


def normalised_weight(weight: float, rest: float) -> float:
    """Share of the listener's attention given to a tie (see ``Network.influence_matrix``).

    A listener whose weights are all zero keeps its own opinion, so a zero tie stays at 0.
    """
    return 0.0 if weight <= 0 else weight / (weight + rest)


def weight_for_share(share: float, rest: float, current: float) -> float:
    """Trust weight giving the tie normalised weight ``share``, the listener's other weights fixed."""
    if not 0 <= share <= 1:
        raise ValueError("The normalised weight must be between 0 and 1.")
    if share == 0:
        return 0.0
    if rest <= 0:  # the tie is all the listener weighs: any positive weight normalises to 1
        if share == 1:
            return current if current > 0 else 1.0
        raise ValueError("The listener has no self-confidence and no other ties, so this tie's "
                         "normalised weight can only be 0 or 1.")
    if share == 1:
        raise ValueError("A normalised weight of 1 would need the listener's self-confidence and "
                         "other trust weights to be 0. Set those first, or pick a value below 1.")
    return share * rest / (1 - share)


def normalised_self_weight(self_weight: float, trust: float) -> float:
    """Share of an agent's attention kept for its own opinion, w_ii (see ``Network.influence_matrix``).

    ``trust`` is the agent's total incoming trust weight (``incoming_trust``). An agent
    whose weights are all zero keeps its own opinion, so then w_ii = 1 whatever s.
    """
    total = self_weight + trust
    return 1.0 if total <= 0 else self_weight / total


def self_weight_for_share(share: float, trust: float, current: float) -> float:
    """Self-confidence giving the agent normalised self-weight ``share``, its trust weights fixed."""
    if not 0 <= share <= 1:
        raise ValueError("The normalised self-confidence must be between 0 and 1.")
    if trust <= 0:  # the agent listens to nobody: it keeps its own opinion whatever s
        if share == 1:
            return current
        raise ValueError("This agent gives no positive trust weight to anyone, so it always keeps "
                         "its own opinion: its normalised self-confidence can only be 1.")
    if share == 1:
        raise ValueError("A normalised self-confidence of 1 would need the agent's trust weights "
                         "to be 0. Set those first, or pick a value below 1.")
    return share * trust / (1 - share)


def update_data(elements: Elements, element_id: str, **changes: Any) -> Elements:
    return [
        {**e, "data": {**e["data"], **changes}} if e["data"]["id"] == element_id else e
        for e in elements
    ]


def restrict_roles(elements: Elements, allowed: tuple[str, ...]) -> Elements:
    """Turn roles a model does not support into regular agents.

    The original role is kept aside in ``data["held_role"]`` and restored when a
    model that supports it is selected again. Setting a role by hand (paint or
    inspector) discards the held role.
    """
    result = []
    for e in elements:
        if not is_node(e):
            result.append(e)
            continue
        data = dict(e["data"])
        wanted = data.get(HELD_ROLE) or data.get("role", REGULAR)
        if wanted in allowed:
            data["role"], data[HELD_ROLE] = wanted, None
        else:
            data["role"] = REGULAR
            data[HELD_ROLE] = wanted
        result.append({**e, "data": data})
    return result


def with_network_values(elements: Elements, network: Network, roles: list[str],
                        traits: Mapping[str, Any] | None = None) -> Elements:
    """Write weights, self-confidence, roles and the given trait masks (indexed as in
    ``from_elements``) onto the elements."""
    index = {n["data"]["id"]: i for i, n in enumerate(nodes(elements))}
    weight = {(u, v): w for u, v, w in network.edges}
    result = []
    for e in elements:
        data = dict(e["data"])
        if is_node(e):
            i = index[data["id"]]
            data["self_weight"] = network.self_weights[i]
            data.update({trait: bool(mask[i]) for trait, mask in (traits or {}).items()})
            if roles[i] != data.get("role", REGULAR):
                data["role"], data[HELD_ROLE] = roles[i], None
        elif data["source"] in index and data["target"] in index:
            data["weight"] = weight[(index[data["source"]], index[data["target"]])]
        result.append({**e, "data": data})
    return result


def held_roles(elements: Elements) -> int:
    """Number of agents whose role is set aside because the current model lacks it."""
    return sum(1 for n in nodes(elements) if n["data"].get(HELD_ROLE))


def with_positions(elements: Elements, positions: Mapping[int, tuple[float, float]]) -> Elements:
    node_index = {n["data"]["id"]: i for i, n in enumerate(nodes(elements))}
    return [
        {**e, "position": {"x": positions[node_index[e["data"]["id"]]][0],
                           "y": positions[node_index[e["data"]["id"]]][1]}}
        if is_node(e) else e
        for e in elements
    ]


def stylesheet(color_by: str, n_nodes: int, n_edges: int, pending: str | None = None,
               inspected: str | None = None, hidden: Iterable[str] = (),
               stubborn: str = STUBBORN, weighted: bool = True) -> list[dict]:
    """Cytoscape styles; ``pending`` and ``inspected`` are element ids to mark.

    ``hidden``: ids of the ties the shown channel does not use. ``stubborn``: role or trait of
    the agents stubborn in the shown channel, the only ones in the stubborn colour (agents of the
    stubborn role look regular otherwise). ``weighted``: edge width follows the trust weight.
    """
    dense = n_edges > DENSE_EDGE_COUNT
    size = 22 if n_nodes <= 60 else 14 if n_nodes <= 150 else 10
    node_style = {
        "width": size, "height": size,
        "border-width": 1.5, "border-color": "#ffffff",
        "font-size": 9, "color": TEXT_SECONDARY,
        "text-valign": "center", "text-halign": "center",
        "label": "data(label)" if n_nodes <= LABEL_NODE_LIMIT else "",
    }
    styles = [
        {"selector": "node", "style": node_style},
        {"selector": "edge", "style": {
            "width": "mapData(weight, 0, 1, 0.6, 2.4)", "line-color": EDGE,
            "opacity": 0.2 if dense else 0.75,
            "curve-style": "haystack" if dense else "bezier",
            "target-arrow-shape": "none" if dense else "triangle",
            "target-arrow-color": EDGE, "arrow-scale": 0.7,
        }},
    ]
    colors = list(ROLE_COLORS.items())
    if stubborn != STUBBORN:  # later rules win: stubborn role as regular, then the channel's own
        colors += [(STUBBORN, ROLE_COLORS[REGULAR]), (stubborn, ROLE_COLORS[STUBBORN])]
    for group, color in colors:
        selector = f"node[?{group}]" if group in TRAITS else f'node[role = "{group}"]'
        if color_by == "role":
            styles.append({"selector": selector, "style": {"background-color": color}})
        else:
            styles.append({"selector": selector, "style": {
                "background-color": "data(color)", "border-color": color, "border-width": 3,
            }})
    if not weighted:
        styles.append({"selector": "edge", "style": {"width": 1.2}})
    hidden = list(hidden)
    if hidden:
        styles.append({"selector": ", ".join(f'edge[id = "{i}"]' for i in hidden),
                       "style": {"display": "none"}})
    if inspected:
        styles += [
            {"selector": f'node[id = "{inspected}"]', "style": {
                "border-color": TEXT_PRIMARY, "border-width": 3}},
            {"selector": f'edge[id = "{inspected}"]', "style": {
                "line-color": TEXT_PRIMARY, "target-arrow-color": TEXT_PRIMARY, "opacity": 1}},
        ]
    if pending:
        styles.append({"selector": f'node[id = "{pending}"]', "style": {
            "border-color": TEXT_PRIMARY, "border-width": 4, "border-style": "dashed"}})
    return styles
