"""Curated scenarios that each illustrate one phenomenon."""

from __future__ import annotations

from dataclasses import dataclass

from .registry import Registry
from .roles import INFORMED, MISINFORMED, STUBBORN
from .scenario import Scenario


@dataclass(frozen=True)
class Preset:
    key: str
    title: str
    lesson: str
    scenario: Scenario


PRESETS: Registry[Preset] = Registry("preset")

for _preset in (
    Preset(
        "consensus", "Consensus by averaging",
        "When agents update their opinions through averaging, they tend to converge to a common opinion. "
        "Notice that, as we connect the network more sparsely (compare the 'Complete' network with the "
        "'Ring' one), it takes longer to reach consensus.",
        Scenario("degroot", topology="complete", n_agents=30, steps=60, seed=1),
    ),
    Preset(
        "stubborn_leader", "One stubborn agent drags everyone",
        "When agents update their opinions through averaging and the network is connected, "
        "a single agent that never changes its mind eventually convinces everyone else.",
        Scenario("degroot", {"stubborn_opinion": 1.0}, topology="small_world", n_agents=30,
                 composition={STUBBORN: 0.04}, placement={STUBBORN: "hubs"}, steps=300, seed=2),
    ),
    Preset(
        "prejudice", "Persistent disagreement from prejudice",
        "When agents aggregates the neighbors opinions but stay partly anchored to their initial "
        "opinion or prejudice (given by the 'susceptibility' parameter), if their prejudices are "
        "different, disagreement never disappears. Notice how increasing the susceptibility (at 1 "
        "is the plain DeGroot averaging, i.e. no prejudice) and see how the same network reaches consensus.",
        Scenario("friedkin_johnsen", {"susceptibility": 0.7, "initial": "uniform"},
                 topology="small_world", n_agents=40, steps=100, seed=3),
    ),
    Preset(
        "clusters", "Bounded confidence creates opinion clusters",
        "In models where agents ignore opinions far from their own, society tends to split into separate "
        "clusters that no longer influence each other. If we increase the confidence bound (maximum diference "
        "between opinions that agents are willing to consider), the clusters merge and eventually everyone agrees.",
        Scenario("hegselmann_krause", {"epsilon": 0.12}, topology="complete", n_agents=60,
                 steps=40, seed=4),
    ),
    Preset(
        "echo_chambers", "Polarised communities (echo chambers)",
        "In communities with many ties inside and few between, each starting in different opinions, "
        "agents will mostly hear views like their own. If agents have a little attachment to their initial "
        "opinion/prejudice, it keeps the communities opinions apart. "
        "remain. Removing the prejudice (susceptibility to 1) allows the communities to converge. Otherwise, "
        "increasing the ties between communities can help in pulling the opinions closer.",
        Scenario("friedkin_johnsen", {"susceptibility": 0.9, "initial": "split"},
                 topology="communities", topology_params={"p_in": 0.3, "p_out": 0.02},
                 n_agents=60, steps=150, seed=5),
    ),
    Preset(
        "wisdom", "A few informed agents teach everyone",
        "What if there are agents that receive informative signals about the true state of the world? "
        "For example, with only 10% of agents receiving informative signals and the network allowing "
        "the information to reach all agents, the whole network learns the truth.",
        Scenario("log_linear_learning", {"accuracy": 0.7}, topology="small_world", n_agents=30,
                 composition={INFORMED: 0.1}, steps=300, seed=6),
    ),
    Preset(
        "wisdom_linear", "Effect of the learning/aggregation rule",
        "How agents aggregate the information they receive (neighbors beliefs and individual evidence) may change the learning dynamics. For example, witht 10% informed agents and a connected network, "
        "everyone end up learning the truth. However, how fast they learn and converge to the truth changes with the aggregation rule. Compare linear and log-linear rules under the same scenario.",
        Scenario("linear_learning", {"accuracy": 0.7}, topology="small_world", n_agents=30,
                 composition={INFORMED: 0.1}, steps=1500, seed=6),
    ),
    Preset(
        "stubborn_minority", "Stubborn minority against informed agents",
        "A small minority of stubborn agents can prevent the rest of the network from learning "
        "the truth, even if there are many informed agents. The stubborn agents keep repeating their false beliefs and prevent convergence.",
        Scenario("log_linear_learning", {"accuracy": 0.7, "conviction": 0.8},
                 topology="random", topology_params={"p": 0.15}, n_agents=30,
                 composition={INFORMED: 0.2, STUBBORN: 0.1}, steps=1500, seed=7),
    ),
    Preset(
        "misinformation_hubs", "Misinformation on the hubs",
        "In the era of misinformation, there can be some agents that are misinformed, i.e. receive evidence from a different state than the "
        "true state, learning and driving their beliefs to that wrong state. The presence of such agents and the information they spread can "
        "have a significant impact on the network. For instance, when misinformation is concentrated on a few highly connected nodes (hubs), they can end up influencing "
        "the beliefs of the whole network to deviate from the truth, even when there are many informed agents in the periphery of the network.",
        Scenario("log_linear_learning", {"accuracy": 0.7}, topology="scale_free", n_agents=40,
                 composition={MISINFORMED: 0.075, INFORMED: 0.25},
                 placement={MISINFORMED: "hubs", INFORMED: "periphery"}, steps=400, seed=8),
    ),
):
    PRESETS.register(_preset)
