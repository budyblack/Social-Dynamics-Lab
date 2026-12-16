"""Curated scenarios that each illustrate one phenomenon."""

from __future__ import annotations

from dataclasses import dataclass

from .models import MODELS
from .parameters import CUSTOM
from .network import community_sizes
from .registry import Registry
from .roles import INFORMED, MISINFORMED, STUBBORN
from .scenario import Scenario, build_population


@dataclass(frozen=True)
class Preset:
    key: str
    title: str
    lesson: str
    scenario: Scenario


PRESETS: Registry[Preset] = Registry("preset")

# Two communities (Rodríguez Farrés & Cerquides 2026, Sect. 7): the paper's two agents become a
# large community of 40 agents and a small one of 10, joined by a few ties. With two-way ties of
# equal weight, an agent's stationary weight is proportional to its self-confidence plus its number
# of ties, in A and in A'. Self-confidence 4 gives the large community 0.90 of the belief network.
# Each community's readings are Scenario settings (interpretation accuracy by group, one row per
# state). The only inspector edit is an interpretation self-confidence of 600 on every agent of the
# small community, which gives it 0.90 of the interpretation network: the scenario has a single
# value for all agents.
_COMMUNITIES = dict(topology="communities", topology_params={"p_in": 0.4, "p_out": 0.01, "share": 0.8},
                    n_agents=50, composition={INFORMED: 1.0}, self_weight=4.0, steps=500, seed=0)
_LEADS_INTERPRETATIONS = {"interpretation_self_weight": 600.0}
_DEMANDING = (0.95, 0.8)  # readings of θ* and θ¹: near-perfect θ*, harmful θ¹
_PLAIN = (0.7, 0.7)


def _readings(*communities: tuple[str, tuple[float, ...]]) -> dict:
    """Stored per-state reading groups: each community (agents, readings) gets fixed values."""
    return {"mode": "each", "rows": [
        {"agents": agents, "target": k,
         "values": {"value": {"distribution": "constant", "params": {"value": value}}}}
        for agents, readings in communities for k, value in enumerate(readings)]}


def _two_communities(params: dict, large: tuple[float, ...], small: tuple[float, ...]) -> Scenario:
    """The example's network drawn from its settings; the small community leads interpretations."""
    first, _ = community_sizes(_COMMUNITIES["n_agents"], _COMMUNITIES["topology_params"]["share"])
    n = _COMMUNITIES["n_agents"]
    settings = Scenario(
        "shared_interpretations",
        {"n_states": 2, "n_signals": 2, "accuracies": CUSTOM,
         "accuracy_groups": _readings((f"0-{first - 1}", large), (f"{first}-{n - 1}", small)),
         "interpretation_network": "equal", "interpretation_self_weight": 1.0, **params},
        **_COMMUNITIES,
    )
    model = MODELS.get(settings.model)
    population = build_population(settings, model.roles, model.traits())
    own = {i: dict(_LEADS_INTERPRETATIONS) for i in range(first, n)}
    return settings.replace(network=population.network, roles=list(population.roles),
                            traits=population.trait_agents(), agent_params=own)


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
                 placement={MISINFORMED: "hubs", INFORMED: "periphery"}, steps=400, seed=4),
    ),
    Preset(
        "interpretations_hurt", "Sharing interpretations can hurt",
        "Fifty agents in two communities, joined by a few ties, judge whether a vaccine works "
        "(θ*) or not (θ¹). Every agent reads its own data correctly, but the communities "
        "observe different data, and the "
        "10 agents of the small community expect an effective vaccine to be almost perfect. The "
        "large community, with 40 agents and most of the ties, leads the belief network. The "
        "small one holds on to its standard (interpretation self-confidence 600) and leads the "
        "interpretation network. Once its standard is shared, the large community's data look "
        "like a failure and everyone comes to believe θ¹. Set the interpretation network to "
        "'None' and everyone learns θ*. This is the example of Rodríguez Farrés and Cerquides "
        "(2026, Sect. 7.2) with each of its two agents replaced by a community. The communities "
        "carry about 0.9 and 0.1 of the weight in each network, as the agents do there.",
        _two_communities({}, (0.5, 0.7), _DEMANDING),
    ),
    Preset(
        "interpretations_rescue", "Shared interpretations rescue a misreading population",
        "Fifty agents in two communities observe the same kind of data, generated by θ*: each "
        "signal points at θ* with probability 0.6. The 10 agents of the small community read "
        "these data correctly. The 40 agents of the large community expect an effective vaccine "
        "to be almost perfect, so on the same data their reading favours θ¹. The large community "
        "leads the belief network, so with interpretations kept private (interpretation network "
        "'None') everyone learns θ¹. The small community holds on to its reading and leads the "
        "interpretation network, and sharing spreads that reading: everyone learns θ*. This is "
        "the example of Rodríguez Farrés and Cerquides (2026, Sect. 7.3) with each of its two "
        "agents replaced by a community.",
        _two_communities({"signals": "common", "signal_accuracy": 0.6}, _DEMANDING, _PLAIN),
    ),
    Preset(
        "interpretations_corrupt", "Shared interpretations corrupt an accurate population",
        "The communities and data of the rescue example, with the readings swapped. The large "
        "community reads the data correctly and leads the belief network. The small community "
        "misreads them and leads the interpretation network. Kept private (interpretation "
        "network 'None'), interpretations let everyone learn θ*. Shared, the small community's "
        "reading spreads and everyone learns θ¹. This is the example of Rodríguez Farrés and "
        "Cerquides (2026, Sect. 7.3) with each of its two agents replaced by a community.",
        _two_communities({"signals": "common", "signal_accuracy": 0.6}, _PLAIN, _DEMANDING),
    ),
):
    PRESETS.register(_preset)
