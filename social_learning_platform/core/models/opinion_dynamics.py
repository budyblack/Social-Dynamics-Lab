"""Classical opinion-dynamics models with scalar opinions in [0, 1]."""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from ..parameters import Parameter
from ..roles import STUBBORN
from .base import MODELS, Family, OpinionModel

FAMILY = Family(
    name="Opinion dynamics",
    information="Opinions only",
    description=(
        "Each agent holds one opinion, a number in [0, 1]. Agents only exchange opinions: every "
        "update uses the current opinions of the agent and of those it listens to (and, in "
        "Friedkin–Johnsen, the agent's own initial opinion). No new information reaches the "
        "agents after t = 0. In the versions implemented here there is no true state of the "
        "world; when one is assumed, as in Golub & Jackson's (2010) reading of DeGroot's model, "
        "each agent's initial opinion is the only signal it ever receives (Jadbabaie et al. 2012, "
        "related literature)."
    ),
    private_signals=False,
)

CAMP_NOISE = 0.08  # standard deviation of opinions around each camp centre (0.25 and 0.75)

INITIAL_DISTRIBUTIONS = (
    ("uniform", "Uniform over [0, 1]"),
    ("two_camps", "Two camps, mixed: each agent near 0.25 or 0.75 at random"),
    ("split", "Two camps, split: first half of the agents near 0.25, second half near 0.75"),
    ("centrist", "Centrist: concentrated around 0.5"),
)

SCALAR_PARAMETERS = (
    Parameter(
        "initial", "Initial opinions", "choice", "uniform", choices=INITIAL_DISTRIBUTIONS,
        symbol="x_i(0)",
        help="How opinions are drawn at the start. Uniform: uniformly at random in [0, 1]. "
             "Two camps, mixed: each agent independently joins the 0.25 or the 0.75 camp with "
             "probability 1/2, whatever its place in the network. Two camps, split: agents "
             "0 to n/2 − 1 (rounded down) join the 0.25 camp and the rest the 0.75 camp; on "
             "'Two communities' each community is one camp. In both camp options an opinion is "
             f"drawn from a normal distribution with standard deviation {CAMP_NOISE} around its "
             "camp. Centrist: normal around 0.5 with standard deviation 0.12. Values are then "
             "clipped to [0, 1]. Stubborn agents start at their fixed opinion, and opinions set "
             "by hand on individual agents override all of these.",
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
        n = self.population.n_agents
        kind = self.params["initial"]
        if kind == "two_camps":
            centres = np.where(self.rng.random(n) < 0.5, 0.25, 0.75)
            opinions = self.rng.normal(centres, CAMP_NOISE)
        elif kind == "split":
            # By index: on the "communities" topology agents 0..n//2-1 are exactly the first block.
            centres = np.where(np.arange(n) < n // 2, 0.25, 0.75)
            opinions = self.rng.normal(centres, CAMP_NOISE)
        elif kind == "centrist":
            opinions = self.rng.normal(0.5, 0.12, n)
        else:
            opinions = self.rng.random(n)
        opinions = np.clip(opinions, 0.0, 1.0)
        opinions[self.stubborn] = self.params["stubborn_opinion"]
        for agent, value in self.population.initial_opinions.items():
            opinions[agent] = value
        self.x0 = opinions.copy()
        return opinions

    def _freeze_stubborn(self, previous: np.ndarray, new: np.ndarray) -> np.ndarray:
        new[self.stubborn] = previous[self.stubborn]
        return new


PROSKURNIKOV_TEMPO = (
    "Proskurnikov, A. V., & Tempo, R. (2017). A tutorial on modeling and analysis of dynamic "
    "social networks. Part I. *Annual Reviews in Control*, 43, 65–79. "
    "https://doi.org/10.1016/j.arcontrol.2017.03.002"
)
DEFFUANT_2000 = (
    "Deffuant, G., Neau, D., Amblard, F., & Weisbuch, G. (2000). Mixing beliefs among "
    "interacting agents. *Advances in Complex Systems*, 3(1–4), 87–98. "
    "https://doi.org/10.1142/S0219525900000078"
)


@MODELS.register
class DeGroot(ScalarOpinionModel):
    key = "degroot"
    name = "DeGroot averaging"
    summary = "Everyone repeatedly averages the opinions of the people they trust."
    description = r"""
At every step each agent replaces its opinion by a **weighted average** of the opinions
of the agents it listens to (itself included):

$$
x_i(t+1) = \sum_{j} w_{ij}\, x_j(t), \qquad w_{ij} \ge 0,\ \sum_j w_{ij} = 1.
$$

The weight $w_{ij}$ is the trust that agent $i$ places on agent $j$. In matrix form
$x(t+1) = W x(t)$: *whether* and *how fast* opinions agree depends only on the network $W$;
*where* they end up also depends on the initial opinions.
Stubborn agents keep $x_s(t) = x_s(0)$ forever.
"""
    insights = (
        r"Without stubborn agents, opinions reach **consensus** if (i) there is a group of "
        r"agents who all listen to each other, directly or through others, and everyone listens "
        r"to this group, directly or through others (with two-way ties: the network is "
        r"connected), and (ii) agents keep some self-confidence ($s>0$). With self-confidence 0 "
        r"opinions can oscillate forever, e.g. on a ring with an even number of agents or on a "
        r"star (seen in this platform's simulations; see Proskurnikov & Tempo 2017 for the general "
        r"convergence conditions).",
        r"The consensus is a weighted average $\sum_i \pi_i\, x_i(0)$ of the initial opinions. "
        r"The weight $\pi_i$ is agent $i$'s *influence*: the left eigenvector of $W$ "
        r"($\pi^\top W = \pi^\top$, $\sum_i \pi_i = 1$; Golub & Jackson 2010). With two-way ties "
        r"of equal trust it is proportional to the agent's number of ties plus its "
        r"self-confidence, so well-connected agents weigh more.",
        "A single stubborn agent eventually drags everyone to its opinion, provided every agent "
        "listens to it, directly or through others; agents it does not reach are not pulled to "
        "it. Two stubborn agents with different opinions create persistent disagreement.",
        "Compare a *Ring* with a *Complete* network, both with equal trust: everyone has the same "
        "number of ties, so both end at the plain average of the initial opinions, but the ring "
        "takes much longer. With *Heterogeneous trust* the end point differs too.",
    )
    references = (
        "DeGroot, M. H. (1974). Reaching a consensus. *Journal of the American Statistical "
        "Association*, 69(345), 118–121. https://doi.org/10.1080/01621459.1974.10480137",
        "Golub, B., & Jackson, M. O. (2010). Naïve learning in social networks and the wisdom "
        "of crowds. *American Economic Journal: Microeconomics*, 2(1), 112–149. "
        "https://doi.org/10.1257/mic.2.1.112",
        PROSKURNIKOV_TEMPO,
    )

    def step(self, state: np.ndarray, t: int) -> np.ndarray:
        return self._freeze_stubborn(state, self.weights @ state)


@MODELS.register
class FriedkinJohnsen(ScalarOpinionModel):
    key = "friedkin_johnsen"
    name = "Friedkin–Johnsen"
    summary = "Agents average their neighbours but stay partly anchored to their initial prejudice."
    description = r"""
Each agent combines social influence with **attachment to its initial opinion**
(its *prejudice*):

$$
x_i(t+1) = \lambda \sum_j w_{ij}\, x_j(t) + (1-\lambda)\, x_i(0).
$$

The susceptibility $\lambda\in[0,1]$ measures openness to influence. As in Friedkin & Johnsen's
own account of their 1990 model (Friedkin & Johnsen 2014), it is one number shared by every agent (later work lets it differ between agents).
$\lambda = 1$ recovers DeGroot and $\lambda = 0$ keeps everyone at its prejudice.
Without stubborn agents and with $\lambda<1$, opinions converge to

$$
x^\star = (1-\lambda)\,(I - \lambda W)^{-1} x(0),
$$

which generally is **not** a consensus. Stubborn agents act like agents with $\lambda_i = 0$:
with $\Lambda = \mathrm{diag}(\lambda_i)$ ($\lambda_i=\lambda$, or $0$ if stubborn) the limit is

$$
x^\star = (I - \Lambda W)^{-1}(I-\Lambda)\, x(0).
$$

This holds whenever every agent is anchored ($\lambda<1$, or stubborn) or listens, directly or through
others, to an anchored agent (Proskurnikov & Tempo 2017, Corollary 22 of arXiv:1701.06307v2): always if $\lambda<1$;
if $\lambda=1$, only when everyone listens, directly or through others, to a stubborn agent.
"""
    insights = (
        "With any susceptibility below 1, disagreement generally does not fully disappear (unless "
        "everyone starts with the same opinion); in typical runs, the lower the susceptibility, "
        "the larger the lasting disagreement.",
        "Agents keep a trace of their prejudice. Those whose prejudice is far from their "
        "neighbours' views move the most, and agents with many listeners pull the others most.",
        "Use *Two camps, split* initial opinions on *Two communities*: each community stays "
        "near its own camp. On a *Complete* network the same camps end up much closer together.",
    )
    references = (
        "Friedkin, N. E., & Johnsen, E. C. (1990). Social influence and opinions. "
        "*Journal of Mathematical Sociology*, 15(3–4), 193–206. "
        "https://doi.org/10.1080/0022250X.1990.9990069",
        "Friedkin, N. E., & Johnsen, E. C. (2014). Two steps to obfuscation. *Social Networks*, "
        "39, 12–13. https://doi.org/10.1016/j.socnet.2014.03.008",
        PROSKURNIKOV_TEMPO,
    )
    parameters = (
        Parameter(
            "susceptibility", "Susceptibility", "float", 0.8, symbol="\\lambda",
            minimum=0.0, maximum=1.0, step=0.01,
            help="Share of each update that comes from the social average (neighbours and the "
                 "agent's own current opinion); the rest pulls the agent back to its prejudice "
                 "(its initial opinion). The same for every non-stubborn agent.",
        ),
        *SCALAR_PARAMETERS,
    )

    def step(self, state: np.ndarray, t: int) -> np.ndarray:
        lam = self.params["susceptibility"]
        new = lam * (self.weights @ state) + (1.0 - lam) * self.x0
        return self._freeze_stubborn(state, new)


def _epsilon(comparison: str) -> Parameter:
    return Parameter(
        "epsilon", "Confidence bound", "float", 0.2, symbol="\\varepsilon",
        minimum=0.01, maximum=1.0, step=0.01,
        help=f"Agents are only influenced by others whose opinion differs from theirs by {comparison}.",
    )


@MODELS.register
class HegselmannKrause(ScalarOpinionModel):
    key = "hegselmann_krause"
    name = "Hegselmann–Krause (bounded confidence)"
    summary = "Agents only average with neighbours whose opinions are close enough to theirs."
    description = r"""
Agents ignore opinions that are too far from their own. At every step, all at once, agent $i$
averages over its **confidants**, the agents it listens to (itself included when its self-confidence $s>0$) whose opinion is
within its confidence bound $\varepsilon$:

$$
N_i(t) = \{\, j : w_{ij} > 0,\ |x_j(t) - x_i(t)| \le \varepsilon \,\},\qquad
x_i(t+1) = \frac{\sum_{j\in N_i(t)} w_{ij}\, x_j(t)}{\sum_{j\in N_i(t)} w_{ij}}.
$$

The network of *who actually listens to whom* changes with the opinions themselves.
This is a network (weighted) generalisation of the original model of Hegselmann & Krause
(2002), where each agent takes the plain, unweighted average of **all** opinions within
$\varepsilon$ of its own (its own included). On a *Complete* network with equal trust and
self-confidence 1 the two coincide.
"""
    insights = (
        r"Opinions freeze into separate **clusters**; the smaller $\varepsilon$, the more "
        r"clusters. On a *Complete* network with uniform initial opinions this platform gives "
        r"about 4 clusters for $\varepsilon = 0.1$ and 2 for $\varepsilon = 0.2$: somewhat fewer "
        r"than $1/(2\varepsilon)$, the rough maximum Deffuant et al. (2000) estimated for their "
        r"pairwise model.",
        r"On a *Complete* network consensus becomes the rule as $\varepsilon$ grows past about "
        r"0.25–0.3; with 30–60 agents, $\varepsilon = 0.25$ gives consensus in only about 35–50% of "
        r"runs. Fortunato (2005) puts the threshold near 0.2 for very large populations. On sparse "
        r"networks such as *Small world*, consensus needs $\varepsilon$ close to 0.5, matching "
        r"Fortunato's numerical finding of 1/2 for networks whose average number of ties per "
        r"agent stays bounded as the population grows.",
        "Clusters stop talking to each other: a simple mechanism for fragmentation and polarisation.",
    )
    references = (
        "Hegselmann, R., & Krause, U. (2002). Opinion dynamics and bounded confidence: models, "
        "analysis and simulation. *Journal of Artificial Societies and Social Simulation*, 5(3), "
        "2. https://www.jasss.org/5/3/2.html",
        "Fortunato, S. (2005). On the consensus threshold for the opinion dynamics of "
        "Krause–Hegselmann. *International Journal of Modern Physics C*, 16(2), 259–270. "
        "https://doi.org/10.1142/S0129183105007078",
        DEFFUANT_2000,
    )
    parameters = (_epsilon("at most this amount"), *SCALAR_PARAMETERS)

    def step(self, state: np.ndarray, t: int) -> np.ndarray:
        close = np.abs(state[:, None] - state[None, :]) <= self.params["epsilon"]
        trust = self.weights * close
        totals = trust.sum(axis=1)
        new = np.where(totals > 0, trust @ state / np.where(totals > 0, totals, 1.0), state)
        return self._freeze_stubborn(state, new)


@MODELS.register
class Deffuant(ScalarOpinionModel):
    key = "deffuant"
    name = "Deffuant–Weisbuch (pairwise bounded confidence)"
    summary = "Random pairs of neighbours meet and compromise if their views are close enough."
    description = r"""
Interactions are **pairwise and random**. Each step consists of $n$ meetings ($n$ = number
of agents), one after another. In each meeting a tie $(j \to i)$ is picked at random; if the
two opinions differ by **less than** $\varepsilon$, the listener moves towards the speaker
(and the speaker towards the listener when the tie is two-way, both using the gap before
the meeting):

$$
|x_i - x_j| < \varepsilon \;\Rightarrow\; x_i \leftarrow x_i + \mu\,(x_j - x_i),
\quad x_j \leftarrow x_j + \mu\,(x_i - x_j).
$$

$\mu\in(0, 0.5]$ is the convergence rate: how much of the gap is closed per meeting.
In the original model (Deffuant et al. 2000) both agents always move; one-way ties, where only
the listener moves, are an extension. Only *who is tied to whom* matters here: trust weights
and self-confidence are ignored (a tie of weight 0 counts as absent).
"""
    insights = (
        r"Like Hegselmann–Krause, opinions split into clusters when $\varepsilon$ is small: "
        r"at most roughly $1/(2\varepsilon)$ large clusters (Deffuant et al.'s rough estimate), "
        r"often with a few small groups near 0 and 1.",
        "Because meetings are random, the final clusters can change from run to run, even from "
        "the same initial opinions.",
        r"A small $\mu$ slows things down and hardly changes the large clusters; a large $\mu$ "
        r"leaves more agents stranded in small minority groups near the extremes "
        r"(Laguna et al. 2004).",
    )
    references = (
        DEFFUANT_2000,
        "Laguna, M. F., Abramson, G., & Zanette, D. H. (2004). Minorities in a model for opinion "
        "formation. *Complexity*, 9(4), 31–36. https://doi.org/10.1002/cplx.20018",
    )
    parameters = (
        _epsilon("less than this amount"),
        Parameter(
            "mu", "Convergence rate", "float", 0.3, symbol="\\mu", minimum=0.01, maximum=0.5,
            step=0.01, help="Fraction of the opinion gap closed in each successful meeting "
                            "(0.5 on a two-way tie: the two agents meet in the middle).",
        ),
        *SCALAR_PARAMETERS,
    )

    def prepare(self) -> None:
        edges = [(u, v) for u, v, w in self.population.network.edges if u != v and w > 0]
        pairs = set(edges)
        self.edges = np.array(edges, dtype=int).reshape(-1, 2)
        self.mutual = np.array([(v, u) in pairs for u, v in edges], dtype=bool)

    def step(self, state: np.ndarray, t: int) -> np.ndarray:
        new = state.copy()
        if not len(self.edges):
            return new
        eps, mu = self.params["epsilon"], self.params["mu"]
        picks = self.rng.integers(0, len(self.edges), size=self.population.n_agents)
        for (speaker, listener), mutual in zip(self.edges[picks], self.mutual[picks]):
            gap = new[speaker] - new[listener]
            if abs(gap) >= eps:
                continue
            if not self.stubborn[listener]:
                new[listener] += mu * gap
            if mutual and not self.stubborn[speaker]:
                new[speaker] -= mu * gap
        return new
