"""Influence networks and the topology generators that build them.

Convention used throughout the platform: an edge ``u -> v`` with weight ``w``
means *agent u influences agent v* (v listens to u). In the row-stochastic
influence matrix ``W`` this is entry ``W[v, u]``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np

from .parameters import Parameter, resolve
from .randomness import TOPOLOGY, TRUST, Streams
from .registry import Registry

Edge = tuple[int, int, float]


@dataclass
class Network:
    """Directed weighted influence graph with per-agent self-confidence."""

    n_agents: int
    edges: list[Edge] = field(default_factory=list)
    self_weights: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.n_agents < 1:
            raise ValueError("A network needs at least one agent.")
        if not self.self_weights:
            self.self_weights = [1.0] * self.n_agents
        if len(self.self_weights) != self.n_agents:
            raise ValueError("self_weights must have one entry per agent.")
        for u, v, w in self.edges:
            if not (0 <= u < self.n_agents and 0 <= v < self.n_agents):
                raise ValueError(f"Edge ({u}, {v}) references a missing agent.")
            if w < 0:
                raise ValueError("Edge weights must be non-negative.")

    def raw_matrix(self) -> np.ndarray:
        """Unnormalised influence matrix: row v holds the weights v gives to others."""
        matrix = np.zeros((self.n_agents, self.n_agents))
        np.fill_diagonal(matrix, self.self_weights)
        for u, v, w in self.edges:
            if u != v:
                matrix[v, u] += w
        return matrix

    def influence_matrix(self) -> np.ndarray:
        """Row-stochastic matrix W. Agents listening to nobody keep their own opinion."""
        matrix = self.raw_matrix()
        isolated = matrix.sum(axis=1) <= 0
        matrix[isolated, isolated] = 1.0
        return matrix / matrix.sum(axis=1, keepdims=True)

    def without_listening(self, agents: np.ndarray) -> Network:
        """Copy without the ties the ``agents`` (a boolean mask) listen through."""
        return Network(self.n_agents, [(u, v, w) for u, v, w in self.edges if not agents[v]],
                       list(self.self_weights))

    def to_digraph(self) -> nx.DiGraph:
        graph = nx.DiGraph()
        graph.add_nodes_from(range(self.n_agents))
        graph.add_weighted_edges_from((u, v, w) for u, v, w in self.edges if u != v)
        return graph

    def audience_sizes(self) -> np.ndarray:
        """Number of listeners of each agent: unweighted out-degree, ignoring zero-weight ties."""
        sizes = np.zeros(self.n_agents, dtype=int)
        for u, _ in {(u, v) for u, v, w in self.edges if u != v and w > 0}:
            sizes[u] += 1
        return sizes

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_agents": self.n_agents,
            "edges": [[int(u), int(v), float(w)] for u, v, w in self.edges],
            "self_weights": [float(w) for w in self.self_weights],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Network:
        return cls(
            n_agents=int(data["n_agents"]),
            edges=[(int(u), int(v), float(w)) for u, v, w in data.get("edges", [])],
            self_weights=[float(w) for w in data.get("self_weights", [])],
        )


GraphBuilder = Callable[[int, dict[str, Any], np.random.Generator], nx.Graph]


@dataclass(frozen=True)
class Topology:
    """A named family of networks (complete, small-world, ...)."""

    key: str
    label: str
    description: str
    builder: GraphBuilder
    parameters: tuple[Parameter, ...] = ()
    layout: str = "spring"
    min_agents: int = 2
    reference: str = ""  # original source of the network model, if any
    hint: str = ""  # one-line summary when the description is longer (see ``Parameter.hint``)

    def build_graph(self, n_agents: int, params: Mapping[str, Any], rng: np.random.Generator) -> nx.DiGraph:
        if n_agents < self.min_agents:
            raise ValueError(f"Topology '{self.label}' needs at least {self.min_agents} agents.")
        graph = self.builder(n_agents, resolve(self.parameters, params), rng)
        graph = graph if graph.is_directed() else graph.to_directed()
        graph = nx.convert_node_labels_to_integers(graph, ordering="sorted")
        graph.remove_edges_from(list(nx.selfloop_edges(graph)))
        return graph


TOPOLOGIES: Registry[Topology] = Registry("topology")

WEIGHTINGS: dict[str, str] = {
    "equal": "Equal trust: every tie has weight 1.",
    "random": "Heterogeneous trust: each direction of each tie gets its own weight, drawn "
              "uniformly between 0.1 and 1 (so trust need not be mutual).",
}
WEIGHTING_NOTE = "Each agent's trust weights and self-confidence are then divided by their total."
WEIGHTING_HINT = "Equal: weight 1 on every tie. Heterogeneous: random weights."


def _seed(rng: np.random.Generator) -> int:
    return int(rng.integers(0, 2**31 - 1))


def _bidirectional_param(one_way: str) -> Parameter:
    return Parameter(
        "bidirectional", "Two-way ties", "bool", True,
        hint="If on, influence flows both ways along each tie.",
        help=f"If on, influence flows both ways along each tie; otherwise {one_way}",
    )


def _ring(n: int, p: dict[str, Any], _: np.random.Generator) -> nx.Graph:
    return nx.cycle_graph(n, create_using=None if p["bidirectional"] else nx.DiGraph)


def _line(n: int, p: dict[str, Any], _: np.random.Generator) -> nx.Graph:
    return nx.path_graph(n, create_using=None if p["bidirectional"] else nx.DiGraph)


def _broadcast_star(n: int, _: dict[str, Any], __: np.random.Generator) -> nx.DiGraph:
    return nx.DiGraph((0, i) for i in range(1, n))


def _listening_hub(n: int, _: dict[str, Any], __: np.random.Generator) -> nx.DiGraph:
    return nx.DiGraph((i, 0) for i in range(1, n))


def _random(n: int, p: dict[str, Any], rng: np.random.Generator) -> nx.Graph:
    return nx.gnp_random_graph(n, p["p"], seed=_seed(rng), directed=p["directed"])


def _small_world(n: int, p: dict[str, Any], rng: np.random.Generator) -> nx.Graph:
    k = p["k"]
    if k % 2 or not 2 <= k < n:
        raise ValueError(
            "Small world needs an even number of local neighbours k smaller than the number of "
            f"agents (got k = {k} with {n} agents)."
        )
    return nx.watts_strogatz_graph(n, k, p["rewire"], seed=_seed(rng))


def _scale_free(n: int, p: dict[str, Any], rng: np.random.Generator) -> nx.Graph:
    return nx.barabasi_albert_graph(n, min(p["m"], n - 1), seed=_seed(rng))


def community_sizes(n: int, share: float) -> list[int]:
    """Sizes of the two groups: the first has ``share`` of the agents (rounded down), and each
    has at least one agent."""
    first = min(max(math.floor(n * share + 1e-9), 1), n - 1)
    return [first, n - first]


def _communities(n: int, p: dict[str, Any], rng: np.random.Generator) -> nx.Graph:
    sizes = community_sizes(n, p.get("share", 0.5))
    probs = [[p["p_in"], p["p_out"]], [p["p_out"], p["p_in"]]]
    return nx.stochastic_block_model(sizes, probs, seed=_seed(rng))


def _grid(n: int, _: dict[str, Any], __: np.random.Generator) -> nx.Graph:
    rows = max(1, int(np.floor(np.sqrt(n))))
    cols = int(np.ceil(n / rows))
    grid = nx.convert_node_labels_to_integers(nx.grid_2d_graph(rows, cols), ordering="sorted")
    return grid.subgraph(range(n)).copy()


for _topology in (
    Topology(
        "complete", "Complete",
        "Everyone listens to everyone: the most connected society possible.",
        lambda n, _, __: nx.complete_graph(n), layout="circle",
    ),
    Topology(
        "ring", "Ring",
        "Agents on a circle, each listening to its two neighbours (only to the previous one if "
        "ties are one-way); information travels slowly.",
        _ring,
        (_bidirectional_param("each agent listens only to the previous one (agent i to agent "
                              "i − 1, and agent 0 to the last agent)."),),
        layout="circle",
    ),
    Topology(
        "line", "Line",
        "Agents in a chain, each listening to its neighbours on both sides (only to the previous "
        "one if ties are one-way); the two ends have a single neighbour.",
        _line,
        (_bidirectional_param("influence flows from lower to higher index: agent i listens only "
                              "to agent i − 1, so agent 0 listens to nobody."),),
        layout="grid",
    ),
    Topology(
        "star", "Star",
        "A central hub talks with every peripheral agent, who only talk with the hub.",
        lambda n, _, __: nx.star_graph(n - 1), layout="concentric",
    ),
    Topology(
        "broadcast_star", "Broadcast star",
        "A single source (agent 0) influences everyone and listens to nobody, like a TV channel.",
        _broadcast_star, layout="concentric",
    ),
    Topology(
        "listening_hub", "Listening hub",
        "Agent 0 listens to everyone but influences nobody, like a pollster; the other agents "
        "listen to nobody.",
        _listening_hub, layout="concentric",
    ),
    Topology(
        "random", "Random G(n, p) (Gilbert / Erdős–Rényi)",
        "Each possible tie exists independently with probability p: the G(n, p) random graph of "
        "Gilbert (1959), usually called Erdős–Rényi (Erdős and Rényi (1959) studied the closely "
        "related G(n, M), with a fixed number of ties). For small p the network may split into "
        "disconnected pieces.",
        _random,
        (
            Parameter("p", "Tie probability", "float", 0.15, symbol="p", minimum=0.01,
                      maximum=1.0, step=0.01,
                      help="Probability that any two agents are connected (each direction "
                           "separately when ties are directed)."),
            Parameter("directed", "Directed ties", "bool", False,
                      help="If on, each direction of a tie is drawn independently with "
                           "probability p; otherwise every tie works both ways."),
        ),
        reference=(
            "Gilbert, E. N. (1959). Random graphs. *The Annals of Mathematical Statistics*, "
            "30(4), 1141–1144. https://doi.org/10.1214/aoms/1177706098; "
            "Erdős, P., & Rényi, A. (1959). On random graphs I. *Publicationes Mathematicae "
            "Debrecen*, 6(3–4), 290–297. https://doi.org/10.5486/PMD.1959.6.3-4.12"
        ),
        hint="Each possible tie exists independently with probability p.",
    ),
    Topology(
        "small_world", "Small world (Watts–Strogatz)",
        "A ring where each agent is tied to its k nearest neighbours, then each tie is moved with "
        "probability β to a randomly chosen agent. Small β (about 0.01–0.1) gives the "
        "'small-world' mix of tightly knit neighbourhoods and short paths found in many real "
        "networks; β = 1 gives an almost random network.",
        _small_world,
        (
            Parameter("k", "Local neighbours", "int", 4, symbol="k", minimum=2, maximum=20,
                      step=2,
                      hint="Neighbours each agent starts tied to; even and smaller than the "
                           "number of agents.",
                      help="Each agent starts connected to its k nearest neighbours on the "
                                   "ring (k/2 on each side); k must be even and smaller than the "
                                   "number of agents."),
            Parameter("rewire", "Shortcut probability", "float", 0.1, symbol="\\beta",
                      minimum=0.0, maximum=1.0, step=0.01,
                      help="Probability that each local tie is moved to a randomly chosen agent, "
                           "creating a shortcut."),
        ),
        layout="circle", min_agents=3,
        reference=(
            "Watts, D. J., & Strogatz, S. H. (1998). Collective dynamics of 'small-world' "
            "networks. *Nature*, 393(6684), 440–442. https://doi.org/10.1038/30918"
        ),
        hint="A ring of local ties, each moved with probability β to a random agent.",
    ),
    Topology(
        "scale_free", "Scale-free (Barabási–Albert)",
        "Grown by preferential attachment: each newcomer ties to m existing agents, preferring "
        "well-connected ones. The number of ties per agent is heavy-tailed: a few agents "
        "(hubs, 'influencers') have many more ties than average, while most have few.",
        _scale_free,
        (
            Parameter("m", "Ties per newcomer", "int", 2, symbol="m", minimum=1, maximum=10,
                      step=1, hint="Number of ties each new agent creates when joining.",
                      help="Number of ties each new agent creates when joining (at most "
                                   "n − 1: larger values are reduced to n − 1)."),
        ),
        reference=(
            "Barabási, A.-L., & Albert, R. (1999). Emergence of scaling in random networks. "
            "*Science*, 286(5439), 509–512. https://doi.org/10.1126/science.286.5439.509"
        ),
        hint="Newcomers prefer well-connected agents: a few hubs, most agents with few ties.",
    ),
    Topology(
        "communities", "Two communities",
        "Two groups, agents 0 to n₁ − 1 and the rest: ties are drawn independently, with "
        "probability p_in inside a group and p_out between groups (a two-block stochastic block "
        "model). Dense "
        "in-group and sparse between-group ties are the structural ingredient often associated "
        "with echo chambers; on its own the network does not make the groups hold different "
        "opinions.",
        _communities,
        (
            Parameter("p_in", "Within-group tie probability", "float", 0.3, symbol="p_{in}",
                      minimum=0.0, maximum=1.0, step=0.01,
                      help="Probability of a tie between two members of the same community."),
            Parameter("p_out", "Between-group tie probability", "float", 0.02, symbol="p_{out}",
                      minimum=0.0, maximum=1.0, step=0.01,
                      help="Probability of a tie between members of different communities."),
            Parameter("share", "Share of the first group", "float", 0.5, symbol="n_1/n",
                      minimum=0.1, maximum=0.9, step=0.05,
                      help="Fraction of the agents in the first group, agents 0 to n₁ − 1, "
                           "rounded down. 0.5 gives two groups of (almost) equal size."),
        ),
        reference=(
            "Holland, P. W., Laskey, K. B., & Leinhardt, S. (1983). Stochastic blockmodels: "
            "First steps. *Social Networks*, 5(2), 109–137. "
            "https://doi.org/10.1016/0378-8733(83)90021-7"
        ),
        hint="Two groups, with ties more likely inside a group (p_in) than between (p_out).",
    ),
    Topology(
        "grid", "Grid",
        "Agents on a near-square grid (open edges, last row possibly incomplete), each listening "
        "only to its up to 4 adjacent neighbours (spatial society).",
        _grid, layout="grid",
    ),
):
    TOPOLOGIES.register(_topology)


def topology_parameter() -> Parameter:
    """The topology as a choice parameter (built on call, so it lists every registered topology)."""
    return Parameter(
        "topology", "Topology", "choice", "small_world", section="network",
        choices=tuple((t.key, t.label) for t in TOPOLOGIES),
        help="Family of networks the ties are drawn from. A topology takes its settings from the "
             "scenario when it has them there, and its defaults otherwise.",
    )


WEIGHTING_PARAMETER = Parameter(
    "weighting", "Trust between agents", "choice", "equal", section="network",
    choices=tuple(WEIGHTINGS.items()), hint=WEIGHTING_HINT,
    help=" ".join([*WEIGHTINGS.values(), WEIGHTING_NOTE]),
)


def trust_weights(
    ties: Sequence[tuple[int, int]], n_agents: int, weighting: str, streams: Streams,
) -> np.ndarray:
    """Weight of each tie ``(u, v)``; heterogeneous weights are drawn per ordered pair of agents."""
    if weighting not in WEIGHTINGS:
        raise ValueError(f"Unknown weighting '{weighting}'.")
    if weighting == "equal" or not len(ties):
        return np.ones(len(ties))
    pair_weights = streams.get(TRUST).uniform(0.1, 1.0, (n_agents, n_agents))
    sources, targets = np.asarray(ties, dtype=int).reshape(-1, 2).T
    return pair_weights[sources, targets]


def generate_network(
    topology: str,
    n_agents: int,
    params: Mapping[str, Any] | None,
    streams: Streams,
    weighting: str = "equal",
    self_weight: float = 1.0,
) -> Network:
    """Sample a network from a registered topology; ties and weights use separate streams."""
    if weighting not in WEIGHTINGS:
        raise ValueError(f"Unknown weighting '{weighting}'.")
    graph = TOPOLOGIES.get(topology).build_graph(int(n_agents), params or {}, streams.get(TOPOLOGY))
    edges = sorted(graph.edges())
    weights = trust_weights(edges, int(n_agents), weighting, streams)
    return Network(
        n_agents=int(n_agents),
        edges=[(int(u), int(v), float(w)) for (u, v), w in zip(edges, weights)],
        self_weights=[float(self_weight)] * int(n_agents),
    )
