"""Classical opinion-dynamics models with scalar opinions in [0, 1]."""

from __future__ import annotations

import dataclasses
from typing import ClassVar

import numpy as np

from ..parameters import CUSTOM, LocalParameter, Parameter
from ..randomness import INITIAL
from ..roles import REGULAR, STUBBORN
from .base import MODELS, Family, OpinionModel

FAMILY = Family(
    name="Opinion dynamics",
    information="Opinions only",
    description=(
        "Each agent holds one opinion, a number in [0, 1]. Agents only exchange opinions: every "
        "update uses the current opinions of the agent and of those it listens to (and, in "
        "Friedkin-Johnsen, the agent's own initial opinion). No new information reaches the "
        "agents after t = 0, and there is no true state of the world to learn."
    ),
    private_signals=False,
)

CAMP_NOISE = 0.08  # standard deviation of opinions around each camp centre (0.25 and 0.75)

INITIAL_DISTRIBUTIONS = (
    ("uniform", "Uniform over [0, 1]"),
    ("two_camps", "Two camps, mixed: each agent near 0.25 or 0.75 at random"),
    ("split", "Two camps, split: first half of the agents near 0.25, second half near 0.75"),
    ("centrist", "Centrist: concentrated around 0.5"),
    (CUSTOM, "Custom: a distribution per group of agents"),
)

SCALAR_PARAMETERS = (
    Parameter(
        "initial", "Initial opinions", "choice", "uniform", choices=INITIAL_DISTRIBUTIONS,
        symbol="x_i(0)",
        hint="How opinions are drawn at the start. Values set on an agent take precedence.",
        help="How opinions are drawn at the start. Uniform: uniformly at random in [0, 1]. "
             "Two camps, mixed: each agent independently joins the 0.25 or the 0.75 camp with "
             "probability 1/2, whatever its place in the network. Two camps, split: agents "
             "0 to n/2 − 1 (rounded down) join the 0.25 camp and the rest the 0.75 camp. On "
             "'Two communities' with equal groups each community is one camp. In both camp options an opinion is "
             f"drawn from a normal distribution with standard deviation {CAMP_NOISE} around its "
             "camp. Centrist: normal around 0.5 with standard deviation 0.12. Values are then "
             "clipped to [0, 1]. Custom: split the agents into groups and choose the "
             "distribution of each group with the button next to this field. Stubborn agents "
             "start at their fixed opinion, and opinions set by hand on individual agents "
             "override all of these.",
    ),
    Parameter(
        "initial_groups", "Initial opinions by group", "distribution", None, symbol="x_i(0)",
        minimum=0.0, maximum=1.0, owner="initial",
        help="Used when Initial opinions is Custom. Every agent is in exactly one group, and "
             "each group has its own distribution (uniform, normal, beta, triangular, "
             "log-normal, exponential, or the same value for all). Each distribution is "
             "restricted to [0, 1] and rescaled to total probability 1, so no value is "
             "clipped. Agents deleted from the network are dropped from their group. One "
             "random number per agent, in agent order, sets where the agent falls in its "
             "group's distribution, so a single group with the uniform distribution on [0, 1] "
             "gives the same opinions as the Uniform option.",
    ),
    Parameter(
        "stubborn_opinion", "Stubborn agents' opinion", "float", 1.0, symbol="x_s",
        minimum=0.0, maximum=1.0, step=0.01, section="agents", role=STUBBORN,
        help="Fixed opinion held by stubborn agents, who never change their mind.",
    ),
)


class ScalarOpinionModel(OpinionModel):
    """Shared initialisation for models whose state is one opinion per agent."""

    family: ClassVar[Family] = FAMILY
    parameters: ClassVar[tuple[Parameter, ...]] = SCALAR_PARAMETERS

    def initial_state(self) -> np.ndarray:
        # One stream per ingredient (noise, camp, uniform), one value per agent.
        n = self.population.n_agents
        kind = self.params["initial"]
        if kind in ("two_camps", "split", "centrist"):
            noise = self.streams.get(INITIAL, "noise").standard_normal(n)
        if kind == "two_camps":
            centres = np.where(self.streams.get(INITIAL, "camp").random(n) < 0.5, 0.25, 0.75)
            opinions = centres + CAMP_NOISE * noise
        elif kind == "split":
            # By index: on the "communities" topology agents 0..n//2-1 are exactly the first block.
            centres = np.where(np.arange(n) < n // 2, 0.25, 0.75)
            opinions = centres + CAMP_NOISE * noise
        elif kind == "centrist":
            opinions = 0.5 + 0.12 * noise
        elif kind == CUSTOM:
            # Same stream as "uniform": one uniform group on [0, 1] reproduces that option.
            opinions = self.custom_values("initial_groups", INITIAL, "uniform")[:, 0]
        else:
            opinions = self.streams.get(INITIAL, "uniform").random(n)
        opinions = np.clip(opinions, 0.0, 1.0)
        opinions[self.stubborn] = self.params["stubborn_opinion"]
        for agent, value in self.population.initial_opinions.items():
            opinions[agent] = value
        self.x0 = opinions.copy()
        return opinions

    def _freeze_stubborn(self, previous: np.ndarray, new: np.ndarray) -> np.ndarray:
        new[self.stubborn] = previous[self.stubborn]
        return new


def _local(param: Parameter, symbol: str, text: str, roles: tuple[str, ...] = (REGULAR,)) -> LocalParameter:
    """``param`` as a value of one agent (non-stubborn by default) or, with no roles, of one tie."""
    return LocalParameter(dataclasses.replace(param, symbol=symbol, help=text, hint=""), roles)


PROSKURNIKOV_TEMPO = (
    "Proskurnikov, A. V., & Tempo, R. (2017). A tutorial on modeling and analysis of dynamic "
    "social networks. Part I. *Annual Reviews in Control*, 43, 65-79. "
    "https://doi.org/10.1016/j.arcontrol.2017.03.002"
)
DEFFUANT_2000 = (
    "Deffuant, G., Neau, D., Amblard, F., & Weisbuch, G. (2000). Mixing beliefs among "
    "interacting agents. *Advances in Complex Systems*, 3(1-4), 87-98. "
    "https://doi.org/10.1142/S0219525900000078"
)

SUSCEPTIBILITY = Parameter(
    "susceptibility", "Susceptibility", "float", 0.8, symbol="\\lambda",
    minimum=0.0, maximum=1.0, step=0.01,
    hint="Share of each update taken from the social average. The rest pulls back to "
         "the initial opinion.",
    help="Share of each update that comes from the weighted average of the current "
         "opinions (the agent's own and those of the agents it listens to). The rest pulls "
         "the agent back to its initial opinion. The same for every non-stubborn agent, unless "
         "an agent is given its own value in the inspector.",
)


@MODELS.register
class DeGroot(ScalarOpinionModel):
    key = "degroot"
    name = "DeGroot averaging"
    summary = (
        "Each agent repeatedly replaces its opinion by a weighted average of its own opinion and "
        "the opinions of the agents it listens to."
    )
    description = r"""
        Each agent holds an opinion $x_i$, a number between 0 and 1. At every step all agents update at
        the same time: each replaces its opinion by a weighted average of the current opinions of
        the agents it listens to, its own included (DeGroot 1974):

        $$
        x_i(t+1) = \sum_{j} w_{ij}\, x_j(t), \qquad w_{ij} \ge 0,\ \sum_j w_{ij} = 1.
        $$

        The weight $w_{ij}$ is how much agent $i$ trusts agent $j$, and it never changes. DeGroot
        wrote the model for opinions that are probability distributions and noted that it applies
        unchanged to numerical estimates (Sect. 7), the case used here.

        If every agent gives some weight to its own opinion ($w_{ii} > 0$), opinions always
        settle. They settle on a common value, a consensus, if and only if at least one agent
        influences everyone else, directly or through others (Proskurnikov & Tempo 2017, Cor. 13).
        With two-way ties this simply means that the network is connected. Without self-weights
        opinions can oscillate forever (DeGroot 1974, Thm. 2). The consensus is a weighted average
        $\sum_i \pi_i\, x_i(0)$ of the initial opinions, where $\pi_i$, agent $i$'s influence, depends
        only on the network: it solves $\pi^\top W = \pi^\top$ with $\sum_i \pi_i = 1$ (DeGroot
        1974, Thm. 3; Golub & Jackson 2010, Prop. 1). Only the agents who influence everyone (directly or indirectly) get
        $\pi_i > 0$. The initial opinions of the others leave no trace (DeGroot 1974, Sect. 6). With
        two-way ties and the same weight on every tie, influence is proportional to an agent's
        number of ties (Golub & Jackson 2010, Sect. II.C), so well-connected agents count more.

        **Beyond the original model.** DeGroot takes the weights as given. Here they come from a
        network: agent $i$ listens to agent $j$ when there is a tie from $j$ to $i$. Each tie has
        trust 1 (*Equal trust*), a random value between 0.1 and 1 (*Heterogeneous trust*), or a value ([0,1]) specified by the user. 
        These are this platform's choices, but every matrix
        they produce, one-way ties included, is a valid DeGroot matrix, so his results apply.
        DeGroot does not discuss stubborn agents. A stubborn agent is the case $w_{ii} = 1$, which
        his model allows, and Proskurnikov & Tempo (2017, Sect. 3.6) study it: if everyone listens,
        directly or through others, to at least one stubborn agent, opinions settle (Cor. 14) at
        values fixed by the stubborn agents' opinions. Its ties to the agents it would listen to
        carry no weight, so the network leaves them out. An agent with no incoming ties also keeps
        its opinion forever ($w_{ii} = 1$).
        """
    insights = (
        r"Set the self-confidence to $w_{ii} = s = 0$ on a *Ring* with an even number of agents or on a "
        r"*Star*. These networks split into two sets of agents that only listen to each other, "
        r"so without self-weight the two sets keep swapping opinions and never agree. "
        r"With $s > 0$ every run reaches consensus.",
        r"Compare *Ring* and *Complete* with equal trust and $s = 1$. Every agent has the same "
        r"number of ties, so both end exactly at the average of the initial opinions. With 30 "
        r"agents the complete network gets there in one step, while the ring needs about 200 "
        r"steps to come within 0.01 of agreement. With *Heterogeneous trust* on the ring the "
        r"consensus moves away from the average.",
        "Add one stubborn agent: if everyone listens to it, directly or through others, all "
        "opinions end at its opinion. With two stubborn agents holding different opinions (set "
        "one by hand), no consensus is reached and the other agents settle between the two "
        "(DeGroot 1974, Thm. 2; Proskurnikov & Tempo 2017, Sects. 3.6 and 6).",
    )
    references = (
        "DeGroot, M. H. (1974). Reaching a consensus. *Journal of the American Statistical "
        "Association*, 69(345), 118-121. https://doi.org/10.1080/01621459.1974.10480137",
        "Golub, B., & Jackson, M. O. (2010). Naïve learning in social networks and the wisdom "
        "of crowds. *American Economic Journal: Microeconomics*, 2(1), 112-149. "
        "https://doi.org/10.1257/mic.2.1.112",
        PROSKURNIKOV_TEMPO,
    )

    def step(self, state: np.ndarray, t: int) -> np.ndarray:
        return self._freeze_stubborn(state, self.weights @ state)


@MODELS.register
class FriedkinJohnsen(ScalarOpinionModel):
    key = "friedkin_johnsen"
    name = "Friedkin-Johnsen"
    summary = (
        "Agents average the opinions of those they listen to but stay partly anchored to their "
        "initial opinion."
    )
    description = r"""
        Friedkin & Johnsen (1990) add one ingredient to DeGroot's model: agents never fully let go
        of where they started. At every step each agent mixes the DeGroot average with its own
        initial opinion $x_i(0)$, often called its prejudice:

        $$
        x_i(t+1) = \lambda \sum_j w_{ij}\, x_j(t) + (1-\lambda)\, x_i(0).
        $$

        The susceptibility $\lambda$ is the share of each update that comes from social influence.
        In the 1990 paper it is a single number for the whole group (Friedkin & Johnsen 2014). With
        $\lambda = 1$ the rule is DeGroot's, and with $\lambda = 0$ everyone is stubborn.

        For any $\lambda < 1$ opinions settle at

        $$
        x^\star = (1-\lambda)\,(I - \lambda W)^{-1} x(0)
        $$

        (Friedkin & Johnsen 1990, eq. 6). Each final opinion is a weighted average of the initial
        opinions of the group. The weight of agent $j$ in agent $i$'s final opinion adds up every
        chain of influence from $j$ to $i$, and longer chains count less (Friedkin & Johnsen 2014,
        eq. 1). Disagreement does not vanish: if everyone ended at a common value $c$, the update
        would give $c = \lambda c + (1-\lambda)\, x_i(0)$, so all agents would have had to start at $c$.

        **Beyond the original model.** As in the DeGroot page, $W$ is built here from a network,
        trust weights and self-confidence. The paper lets the
        weight of the initial opinion be a separate number, here it is $1 - \lambda$, one of the
        cases the paper considers, so opinions stay between 0 and 1. The susceptibility is the same
        for every agent, as in 1990, unless an agent is given its own $\lambda_i$ in the inspector.
        It does not depend on self-confidence. Friedkin and Johnsen's
        later work lets it differ between agents and ties it to self-confidence,
        $1 - \lambda_i = w_{ii}$ (Proskurnikov & Tempo 2017, Sect. 6). Here stubborn agents act as agents with
        $\lambda_i = 0$, and with $\Lambda = \mathrm{diag}(\lambda_i)$ opinions settle at

        $$
        x^\star = (I - \Lambda W)^{-1}(I-\Lambda)\, x(0)
        $$

        whenever every agent has $\lambda_i < 1$ or listens, directly or through others, to an agent
        that does (Proskurnikov & Tempo 2017, Cor. 22). This always holds when every
        $\lambda_i < 1$. If every non-stubborn agent has $\lambda_i = 1$, everyone must listen,
        directly or through others, to a stubborn agent.
        """
    insights = (
        r"Change the susceptibility on *Small world* with 30 agents and uniform initial opinions. "
        r"The spread of opinions (standard deviation) starts near 0.29 and ends at about 0.17 for "
        r"$\lambda = 0.5$, 0.09 for $\lambda = 0.8$ and 0.03 for $\lambda = 0.95$ (this "
        r"platform's simulations, 20 runs). In every run, a higher $\lambda$ left less "
        r"disagreement.",
        r"Use *Two camps, split* initial opinions with $\lambda = 0.8$. On *Two communities*, "
        r"where most ties stay inside each community, the two halves start about 0.49 apart and "
        r"end 0.38 apart on average (this platform, 30 agents, 20 runs). On *Complete* with equal "
        r"trust and $s = 1$ every agent ends at $(1-\lambda)\,x_i(0) + \lambda\,\bar{x}(0)$, "
        r"where $\bar{x}(0)$ is the initial average, so the gap becomes exactly "
        r"$(1 - \lambda)$ times the initial gap, about 0.10.",
    )
    references = (
        "Friedkin, N. E., & Johnsen, E. C. (1990). Social influence and opinions. "
        "*Journal of Mathematical Sociology*, 15(3-4), 193-206. "
        "https://doi.org/10.1080/0022250X.1990.9990069",
        "Friedkin, N. E., & Johnsen, E. C. (2014). Two steps to obfuscation. *Social Networks*, "
        "39, 12-13. https://doi.org/10.1016/j.socnet.2014.03.008",
        PROSKURNIKOV_TEMPO,
    )
    parameters = (SUSCEPTIBILITY, *SCALAR_PARAMETERS)
    local_parameters = (
        _local(SUSCEPTIBILITY, "\\lambda_i",
               "Share of this agent's update that comes from the weighted average of the current "
               "opinions. The rest pulls it back to its initial opinion."),
    )

    def prepare(self) -> None:
        self.susceptibility = self.agent_values("susceptibility")

    def step(self, state: np.ndarray, t: int) -> np.ndarray:
        lam = self.susceptibility
        new = lam * (self.weights @ state) + (1.0 - lam) * self.x0
        return self._freeze_stubborn(state, new)


def _epsilon(comparison: str) -> Parameter:
    return Parameter(
        "epsilon", "Confidence bound", "float", 0.2, symbol="\\varepsilon",
        minimum=0.01, maximum=1.0, step=0.01,
        help=f"An agent is only influenced by agents it listens to whose opinion differs from its "
             f"own by {comparison}. The same for every agent, unless an agent is given its own "
             f"value in the inspector.",
    )


def _local_epsilon(param: Parameter, comparison: str) -> LocalParameter:
    return _local(param, "\\varepsilon_i",
                  f"This agent is only influenced by agents it listens to whose opinion differs "
                  f"from its own by {comparison}.")


HK_EPSILON = _epsilon("at most this amount")
DEFFUANT_EPSILON = _epsilon("less than this amount")
DEFFUANT_MU = Parameter(
    "mu", "Convergence parameter", "float", 0.3, symbol="\\mu", minimum=0.01, maximum=0.5,
    step=0.01,
    hint="Fraction of the opinion gap each moving agent closes when two agents meet.",
    help="Fraction of the opinion gap that each moving agent closes in a meeting where the two "
         "opinions differ by less than ε. With 0.5 on a two-way tie the two agents meet in the "
         "middle. On a one-way tie only the listener moves. The same for every tie, unless a tie "
         "is given its own value in the inspector.",
)


@MODELS.register
class HegselmannKrause(ScalarOpinionModel):
    key = "hegselmann_krause"
    name = "Hegselmann-Krause (bounded confidence)"
    summary = "Agents average only the opinions that are close enough to their own."
    description = r"""
        Hegselmann & Krause (2002) model agents who ignore opinions too far from their own. At every
        step all agents update at once, and each takes the average of the opinions that lie within a
        distance $\varepsilon$ of its own, the confidence bound. Here only the agents it listens to
        count, each with its trust weight. These are its confidants:

        $$
        N_i(t) = \{\, j : w_{ij} > 0,\ |x_j(t) - x_i(t)| \le \varepsilon \,\},\qquad
        x_i(t+1) = \frac{\sum_{j\in N_i(t)} w_{ij}\, x_j(t)}{\sum_{j\in N_i(t)} w_{ij}}.
        $$

        The agent is one of its own confidants when its self-confidence $s > 0$. An agent with no
        confidants keeps its opinion. Because who counts depends on the current opinions, the
        network of who actually influences whom changes as opinions move.

        In the original model, with the same $\varepsilon$ for everyone, opinions keep their order
        and two agents more than $\varepsilon$ apart never come close again (Hegselmann & Krause
        2002, Properties I-II). After finitely many steps the agents form groups that each hold one
        opinion and never change again (Theorem 6), and different groups end more than
        $\varepsilon$ apart (Lorenz 2007). In Hegselmann & Krause's simulations with 625 agents and
        uniformly random initial opinions, $\varepsilon = 0.15$ ends in two camps, $\varepsilon = 0.25$ typically in a
        consensus of all or almost all agents, and every run with $\varepsilon > 0.4$ in consensus
        (Sect. 4.1). For large populations Fortunato (2005) finds that consensus needs
        $\varepsilon$ above about 0.2 when everyone listens to everyone, and about 1/2 on square
        lattices, scale-free networks and sparse random networks. He conjectures that 1/2 holds on
        every network where the average number of ties per agent stays bounded as the population
        grows.

        **Beyond the original model.** On a *Complete* network with equal trust and $s = 1$ the rule
        above is exactly the original one. Limiting each agent to those it listens to follows
        Fortunato (2005), who uses networks with two-way ties, plain averages and agents updated one
        at a time. One-way ties, unequal trust, agents with their own confidence bound
        $\varepsilon_i$ (set in the inspector) and stubborn agents, who keep their opinion and pull
        only agents within $\varepsilon$ of it, are this platform's additions, and the results above
        are not proved for them. The papers above start from uniformly random opinions, or evenly
        spaced ones in some of Hegselmann & Krause's runs.
        """
    insights = (
        r"On *Complete* with 100 agents and uniform initial opinions, the number of final groups "
        r"falls as $\varepsilon$ grows.",
        r"Larger populations agree more easily. Fix an $\varepsilon$ and the *Complete* network, then "
        r"increase the population size. "
        r"As the population grows, the likelihood of consensus increases."
        r"Sparse networks need a much larger $\varepsilon$. Change to *Small world* ($k = 4$, "
        r"$\beta = 0.1$ for example), and see how the consesnus occurs much less frequently than in the case before.",
    )
    references = (
        "Hegselmann, R., & Krause, U. (2002). Opinion dynamics and bounded confidence: models, "
        "analysis and simulation. *Journal of Artificial Societies and Social Simulation*, 5(3), "
        "2. https://www.jasss.org/5/3/2.html",
        "Fortunato, S. (2005). On the consensus threshold for the opinion dynamics of "
        "Krause-Hegselmann. *International Journal of Modern Physics C*, 16(2), 259-270. "
        "https://doi.org/10.1142/S0129183105007078",
        "Lorenz, J. (2007). Continuous opinion dynamics under bounded confidence: A survey. "
        "*International Journal of Modern Physics C*, 18(12), 1819-1838. "
        "https://doi.org/10.1142/S0129183107011789",
    )
    parameters = (HK_EPSILON, *SCALAR_PARAMETERS)
    local_parameters = (_local_epsilon(HK_EPSILON, "at most this amount"),)

    def prepare(self) -> None:
        self.epsilon = self.agent_values("epsilon")

    def step(self, state: np.ndarray, t: int) -> np.ndarray:
        # Row i compares with agent i's own bound.
        close = np.abs(state[:, None] - state[None, :]) <= self.epsilon[:, None]
        trust = self.weights * close
        totals = trust.sum(axis=1)
        new = np.where(totals > 0, trust @ state / np.where(totals > 0, totals, 1.0), state)
        return self._freeze_stubborn(state, new)


@MODELS.register
class Deffuant(ScalarOpinionModel):
    key = "deffuant"
    name = "Deffuant-Weisbuch (pairwise bounded confidence)"
    summary = (
        "Random pairs of connected agents meet and move towards each other if their opinions are "
        "close enough."
    )
    description = r"""
        In the model of Deffuant et al. (2000) agents meet in random pairs, one meeting at a time.
        If the two opinions differ by less than the confidence bound $\varepsilon$, each agent moves
        a fraction $\mu$ of the way towards the other; otherwise neither changes:

        $$
        |x_i - x_j| < \varepsilon \;\Rightarrow\; x_i \leftarrow x_i + \mu\,(x_j - x_i),
        \quad x_j \leftarrow x_j + \mu\,(x_i - x_j).
        $$

        The convergence parameter $\mu$ is between 0 and 0.5. At 0.5 the two meet in the middle.

        Deffuant et al. simulate 1000 to 2000 agents who can all meet each other, starting from
        uniformly random opinions. A large $\varepsilon$ (0.5 in their example) ends in a single
        group at the average opinion, and smaller values end in several groups that no longer
        interact. The number of groups depends mainly on $\varepsilon$ and is roughly at most
        $1/(2\varepsilon)$, while $\mu$ and the number of agents mostly change how long it takes.
        For intermediate $\varepsilon$ a few percent of the agents end in small groups near 0 and 1.
        Laguna et al. (2004, Figs. 2-3) find these small groups more often when $\mu$ is larger, with
        the large groups unchanged. On a square lattice, where each agent meets only its four
        neighbours, the results for $\varepsilon > 0.3$ are similar but with more isolated
        extremists (Deffuant et al. 2000). With $\mu = 1/2$, Fortunato (2004) finds that all agents
        agree when $\varepsilon > 1/2$, on complete, lattice, random and scale-free networks alike,
        while large populations below 1/2 keep at least two groups.

        **Beyond the original model.** With a *Complete* network and two-way ties the platform runs
        the original rule. On other networks each meeting picks one tie at random, as in Deffuant et
        al.'s lattice. Fortunato instead pairs each agent in turn with a random neighbour. With a
        one-way tie only the listener moves, which is this platform's option. One step is $n$
        meetings, $n$ being the number of agents (Deffuant et al. count time in blocks of 1000
        meetings). Trust weights and self-confidence play no role: only who is tied to whom
        matters. Stubborn agents, who never move but still pull agents within $\varepsilon$ of
        them, are this platform's addition. A stubborn agent listens to nobody, so the ties into it
        are dropped and its neighbours meet it only through the ties they listen through. The camp
        and centrist initial
        distributions (the papers above start from uniform opinions). The inspector can also give
        an agent its own bound $\varepsilon_i$, which decides whether that agent moves in a
        meeting, and a tie its own $\mu_{ij}$. The results above use one $\varepsilon$ and one
        $\mu$ for everyone.
        """
    insights = (
        r"On *Complete* with 100 agents, uniform initial opinions and $\mu = 0.3$, "
        r"$\varepsilon = 0.1$ leaves on average 4.4 large groups (each with at least 10% of the "
        r"agents) and $\varepsilon = 0.2$ leaves 2.3, close to the $1/(2\varepsilon)$ estimate.",
        r"Compare $\mu = 0.5$ with $\mu = 0.05$ on *Complete* with 100 agents and "
        r"$\varepsilon = 0.35$, running long enough for opinions to stop changing (3000 steps). "
        r"With $\mu = 0.5$ a few agents end apart, below 0.25 or above 0.75, in many different seed runs. Instead, with "
        r"$\mu = 0.05$, this happens much less frequently as we vary the seed. Laguna et al. (2004) report the same effect "
        r"in larger populations.",
        r"On *Grid* with 400 agents, $\mu = 0.3$ and $\varepsilon = 0.3$, the largest group holds "
        r"on average 89% of the agents and about 18 agents end isolated, against 97% and almost "
        r"none on *Complete* (this platform, 20 runs, 5000 steps). At $\varepsilon = 0.15$ the grid "
        r"breaks into about 170 groups, the largest with 9% of the agents.",
    )
    references = (
        DEFFUANT_2000,
        "Laguna, M. F., Abramson, G., & Zanette, D. H. (2004). Minorities in a model for opinion "
        "formation. *Complexity*, 9(4), 31-36. https://doi.org/10.1002/cplx.20018",
        "Fortunato, S. (2004). Universality of the threshold for complete consensus for the "
        "opinion dynamics of Deffuant et al. *International Journal of Modern Physics C*, 15(9), "
        "1301-1307. https://doi.org/10.1142/S0129183104006728",
    )
    parameters = (DEFFUANT_EPSILON, DEFFUANT_MU, *SCALAR_PARAMETERS)
    local_parameters = (
        _local_epsilon(DEFFUANT_EPSILON, "less than this amount"),
        _local(DEFFUANT_MU, "\\mu_{ij}",
               "Fraction of the opinion gap that the listener closes when it meets the speaker "
               "through this tie. On a two-way tie each direction has its own value.", roles=()),
    )

    def prepare(self) -> None:
        edges = [(u, v) for u, v, w in self.channel_network(self.channels[0]).edges if u != v and w > 0]
        pairs = set(edges)
        self.edges = np.array(edges, dtype=int).reshape(-1, 2)
        self.mutual = np.array([(v, u) in pairs for u, v in edges], dtype=bool)
        self.epsilon = self.agent_values("epsilon")
        # μ of each tie, and of the opposite tie (used when the speaker moves too).
        self.mu = self.tie_values("mu", self.edges)
        self.mu_back = self.tie_values("mu", self.edges[:, ::-1])

    def step(self, state: np.ndarray, t: int) -> np.ndarray:
        new = state.copy()
        if not len(self.edges):
            return new
        # One uniform per meeting mapped to a tie: a fixed number of draws per step.
        draws = self.rng.random(self.population.n_agents)
        picks = np.minimum((draws * len(self.edges)).astype(int), len(self.edges) - 1)
        for pick in picks:
            speaker, listener = self.edges[pick]
            gap = new[speaker] - new[listener]
            # Each agent moves only if the gap is within its own bound.
            if abs(gap) < self.epsilon[listener] and not self.stubborn[listener]:
                new[listener] += self.mu[pick] * gap
            if self.mutual[pick] and abs(gap) < self.epsilon[speaker] and not self.stubborn[speaker]:
                new[speaker] -= self.mu_back[pick] * gap
        return new
