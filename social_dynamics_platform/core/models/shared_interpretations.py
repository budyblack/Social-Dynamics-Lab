"""Social learning with shared interpretations (Rodríguez Farrés & Cerquides, 2026).

Agents pool their beliefs over the belief network A, as in log-linear learning, and their
interpretations (likelihood models) over a second network A'. Each agent then updates its
pooled belief with Bayes' rule, reading its signal through its freshly pooled interpretation.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from ..channels import BELIEFS, INTERPRETATIONS, Channel
from ..distributions import LAYOUTS, Component, Domain, Layout, Mode
from ..network import Network
from ..parameters import CUSTOM, LocalParameter, Parameter
from ..randomness import ACCURACY as ACCURACY_STREAM
from ..randomness import INTERPRETATION_TRUST
from ..roles import INFORMED, MISINFORMED, REGULAR, STUBBORN
from .base import MODELS
from .social_learning import (
    ACCURACIES,
    ACCURACY,
    AGENT_PARAMETERS,
    INITIAL_BELIEFS,
    INITIAL_GROUPS,
    LOCAL_P_INFORMED,
    LOCAL_P_MISINFORMED,
    LOCAL_TARGET,
    MTJ_2018,
    N_SIGNALS,
    N_STATES,
    TRUE_STATE,
    SocialLearningModel,
    accuracy_groups,
    log_normalize,
    state_label,
)

RC_2026 = (
    "Rodríguez Farrés, P., & Cerquides, J. (2026). Contagious misinterpretations: Social learning "
    "with shared interpretations. *arXiv preprint* arXiv:2610.20381. https://arxiv.org/abs/2610.20381"
)

# Signal distributions
MATCHED, COMMON = "matched", "common"
# Interpretation networks A'
SAME, EQUAL, RANDOM, PRIVATE = "same", "equal", "random", "private"


def reading_odds(readings: np.ndarray, n_signals: int) -> np.ndarray:
    """Log-odds log(a / b) of a reading a against b = (1 − a)/(m − 1), the other signals."""
    return np.log(readings) - np.log((1.0 - readings) / (n_signals - 1))


def odds_likelihood(odds: np.ndarray, n_signals: int, points: np.ndarray | bool) -> np.ndarray:
    """log ℓ(ω|θᵏ) from the log-odds of θᵏ: ``points`` tells whether ω points at θᵏ."""
    return np.where(points, odds, 0.0) - np.logaddexp(odds, np.log(n_signals - 1))


def reading_table(readings: np.ndarray, n_signals: int) -> np.ndarray:
    """Likelihood ℓ(ω|θᵏ): the signal pointing at θᵏ has probability ``readings[k]``, the
    other signals share the rest equally. Shape ``(len(readings), n_signals)``."""
    d = len(readings)
    table = np.repeat(((1.0 - readings) / (n_signals - 1))[:, None], n_signals, axis=1)
    table[np.arange(d), np.arange(d)] = readings
    return table


# The same keys as the other learning models' accuracy: here it sets only the interpretations.
READINGS = dataclasses.replace(
    ACCURACIES, label="Interpretation accuracy across agents",
    hint="Whether every agent starts with the same interpretation accuracy, or its own drawn at "
         "random.",
    help="Homogeneous: every agent starts with interpretation accuracy a for every state. "
         "Heterogeneous: each agent draws its own readings once, at the start, from a "
         "distribution per group of agents set with the button next to this field: one a_i for "
         "every state, or one reading a_i(θᵏ) per state. It sets only the interpretations, not the data (see the signal distribution). "
         "In both cases an agent can be given its own reading of each state in the inspector.",
)
READING = dataclasses.replace(
    ACCURACY, label="Interpretation accuracy",
    hint="Every agent's initial reading of each state: the probability of the signal that points "
         "at it.",
    help="Every agent's initial interpretation of each state θᵏ: the agent expects the signal that "
         "points at θᵏ with probability a if θᵏ were true, and the other m − 1 signals with "
         "probability (1 − a)/(m − 1) each. It describes what agents expect, not the data they "
         "observe (see the signal distribution). Used when the interpretation accuracy is "
         "homogeneous. An agent can be given its own reading of each state in the inspector.",
)
EACH_STATE = "each"


class ReadingLayout(Layout):
    """Rows of interpretation accuracies: one value for every state, or one row per state.

    In the "each" mode a row is for one state (its target) and draws the agent's reading of
    it, a_i(θᵏ); every agent needs one row per state.
    """

    key = "readings"
    modes = (
        Mode("same", "Same for every state",
             "Each row draws one accuracy a_i, the agent's reading of every state."),
        Mode(EACH_STATE, "Each state",
             "Each row draws the reading a_i(θᵏ) of one state, and every agent needs one row "
             "for each state. An agent can then expect, for example, near-perfect evidence if "
             "θ* were true and weaker evidence if θ¹ were."),
    )
    modes_label = "What each row sets"
    target_name = "state"

    def components(self, domain: Domain, mode: str | None,
                   context: Mapping[str, Any]) -> tuple[Component, ...]:
        return (Component("value", "Reading of" if mode == EACH_STATE else "", domain),)

    def targets(self, mode: str | None, context: Mapping[str, Any]) -> tuple[str, ...]:
        if mode != EACH_STATE:
            return ()
        return tuple(state_label(k) for k in range(N_STATES.coerce(context.get("n_states"))))


LAYOUTS.register(ReadingLayout())

READING_GROUPS = dataclasses.replace(
    accuracy_groups("accuracy_groups", "Interpretation accuracy by group", "a_i", READINGS.key, ""),
    layout=ReadingLayout.key,
    help="Used when the interpretation accuracy is heterogeneous. Same for every state: every "
         "agent is in exactly one group, which draws its accuracy a_i, used as its reading of "
         "every state. Each state: every group is for one state and draws the reading a_i(θᵏ) "
         "of that state, and every agent is in exactly one group per state. Distributions are "
         "restricted to [0.01, 0.99]. One random number per agent (and state), in agent order, "
         "sets where the agent falls in its group's distribution. Agents draw their readings "
         "once, at the start. They set the interpretations only, not the data. A reading set on "
         "an agent in the inspector takes precedence.",
)
SIGNALS = Parameter(
    "signals", "Signal distribution", "choice", MATCHED,
    choices=((MATCHED, "Each agent's own reading of the source state"),
             (COMMON, "Homogeneous data accuracy q: the same for every agent"),
             (CUSTOM, "Heterogeneous data accuracy: drawn per group of agents")),
    hint="Whether agents observe what their own reading predicts, or data of a given accuracy. "
         "It sets only the data, never the interpretations.",
    help="Distribution f_i of the signals an agent observes. The source state is θ* for informed "
         "agents and the target for misinformed ones. Own reading: f_i is the agent's initial "
         "interpretation of the source state, so every agent reads its own data correctly (the "
         "well-specified case). Homogeneous: signals point at the source state with probability "
         "q and the other values share 1 − q, whatever agents expect. Heterogeneous: the same, "
         "with each agent's q_i drawn from a distribution per group of agents, set with the "
         "button next to this field. Here homogeneous and heterogeneous refer to the data "
         "only: the interpretations have their own choice, the interpretation accuracy across "
         "agents. In every case an informed or misinformed agent can be given its own q_i in "
         "the inspector.",
)
SIGNAL_ACCURACY = Parameter(
    "signal_accuracy", "Data accuracy", "float", 0.7, symbol="q", minimum=0.01, maximum=0.99,
    step=0.01, shown_when=("signals", (COMMON,)),
    hint="What the signals actually look like, whatever agents expect: the probability that a "
         "signal points at its source state.",
    help="Used when the data accuracy is homogeneous. Probability that a signal "
         "points at the state that generated it. The other m − 1 values share 1 − q equally. "
         "q describes the data agents observe, while the interpretation accuracy a (and each "
         "agent's readings) describes what they expect to observe. When the two differ, agents "
         "expect data they do not observe. An informed or misinformed agent can be given its own "
         "value in the inspector.",
)
SIGNAL_ACCURACY_GROUPS = accuracy_groups(
    "signal_accuracy_groups", "Data accuracy by group", "q_i", SIGNALS.key,
    "It sets only the data the agent observes, not its interpretations.")
INTERPRETATION_NETWORK = Parameter(
    "interpretation_network", "Interpretation network", "choice", SAME, symbol="A'",
    section="network",
    choices=((SAME, "Same as the belief network (A' = A)"),
             (EQUAL, "Same ties, equal weights"),
             (RANDOM, "Same ties, random weights"),
             (PRIVATE, "None: interpretations stay private (A' = I)")),
    hint="Who listens to whose interpretations. Single ties and agents can be changed in the "
         "inspector.",
    help="Who listens to whose interpretations. It uses the ties drawn on the canvas. Same: A' "
         "copies the trust weights and self-confidences of the belief network. Equal: weight 1 "
         "on every tie, including ties with trust weight 0, and interpretation self-confidence "
         "s'. Random: each direction of each tie gets its own weight, drawn uniformly between "
         "0.1 and 1, and self-confidence s'. Each agent's weights are then divided by their "
         "total, as in the belief network. In the inspector a tie can get its own "
         "interpretation weight and an agent its own interpretation self-confidence. None: "
         "every agent keeps its initial interpretation, which is belief-only learning.",
)
INTERPRETATION_SELF_WEIGHT = Parameter(
    "interpretation_self_weight", "Interpretation self-confidence", "float", 1.0, symbol="s'",
    minimum=0.0, maximum=5.0, step=0.1, section="network",
    shown_when=("interpretation_network", (EQUAL, RANDOM)),
    hint="Weight of an agent's own interpretation, used with equal or random weights.",
    help="Unnormalised weight of an agent's own interpretation in the interpretation network, "
         "on the same scale as its interpretation weights. Used when the interpretation network "
         "has equal or random weights. With the same network as beliefs, the agent's "
         "self-confidence s is used instead.",
)


def _shares_interpretations(context: Mapping[str, Any]) -> bool:
    return context.get("interpretation_network", SAME) != PRIVATE


def _reading_parameter(k: int) -> LocalParameter:
    label = state_label(k)
    return LocalParameter(
        Parameter(f"reading_{k}", f"Reading of {label}", "float", READING.default,
                  symbol=f"a_i({label})", minimum=READING.minimum, maximum=READING.maximum,
                  step=READING.step,
                  help=f"This agent's initial interpretation of {label}: the probability it "
                       f"expects for the signal that points at {label} if {label} were true. "
                       "The other signals share the rest equally."),
        (REGULAR, INFORMED, MISINFORMED, STUBBORN),
        fallback=lambda context: ("drawn" if context.get(READINGS.key) == CUSTOM
                                  else f"{context[READING.key]:g}"),
        applies=lambda context: k < N_STATES.coerce(context.get("n_states")),
    )


def _signal_accuracy_fallback(context: Mapping[str, Any]) -> str:
    return {MATCHED: "own reading", CUSTOM: "drawn"}.get(context.get("signals"),
                                                          f"{context['signal_accuracy']:g}")


INTERPRETATION_SECTION = "Interpretation network A′"


def scenario_interpretation_weight(context: Mapping[str, Any], trust: float) -> float | None:
    """Unnormalised A' weight of a tie without an own value (``None``: drawn at random)."""
    return {SAME: trust, EQUAL: 1.0}.get(context.get("interpretation_network"))


def scenario_interpretation_self_weight(context: Mapping[str, Any], self_weight: float) -> float:
    """Unnormalised A' weight of an agent on itself without an own value."""
    if context.get("interpretation_network") == SAME:
        return self_weight
    return float(context["interpretation_self_weight"])


def _self_weight_fallback(context: Mapping[str, Any]) -> str:
    if context.get("interpretation_network") == SAME:
        return "self-confidence s"
    return f"{context['interpretation_self_weight']:g}"


def _tie_weight_fallback(context: Mapping[str, Any]) -> str:
    return {SAME: "trust weight", EQUAL: "1", RANDOM: "random"}.get(
        context.get("interpretation_network"), "—")


LOCAL_INTERPRETATION_SELF_WEIGHT = LocalParameter(
    dataclasses.replace(
        INTERPRETATION_SELF_WEIGHT, symbol="s'_i", maximum=1000.0, hint="", shown_when=None,
        help="Unnormalised weight this agent gives to its own interpretation in the "
             "interpretation network. Its interpretation weights and this value are divided by "
             "their total."),
    (REGULAR, INFORMED, MISINFORMED, STUBBORN),
    fallback=_self_weight_fallback, applies=_shares_interpretations, section=INTERPRETATION_SECTION,
    channel=INTERPRETATIONS.key,
)
LOCAL_INTERPRETATION_WEIGHT = LocalParameter(
    Parameter("interpretation_weight", "Interpretation weight", "float", 1.0, symbol="w'",
              minimum=0.0, maximum=100.0,
              help="Unnormalised weight the listener gives to the speaker's interpretation in the "
                   "interpretation network A'. 0 removes the tie from A' and keeps it in the "
                   "belief network."),
    fallback=_tie_weight_fallback, applies=_shares_interpretations, section=INTERPRETATION_SECTION,
    channel=INTERPRETATIONS.key,
)
LOCAL_SIGNAL_ACCURACY = LocalParameter(
    dataclasses.replace(
        SIGNAL_ACCURACY, symbol="q_i", hint="", shown_when=None,
        help="Probability that a signal this agent observes points at its source state. It "
             "replaces the scenario's signal distribution for this agent, whatever its reading."),
    (INFORMED, MISINFORMED), fallback=_signal_accuracy_fallback,
)


@MODELS.register
class SharedInterpretationLearning(SocialLearningModel):
    key = "shared_interpretations"
    name = "Shared interpretations (Rodríguez Farrés & Cerquides)"
    summary = (
        "Agents share their beliefs over one network and their interpretation of the evidence over "
        "another, then update on their private signal read through the shared interpretation."
    )
    parameters: ClassVar[tuple[Parameter, ...]] = (
        N_STATES, N_SIGNALS, READINGS, READING_GROUPS, READING, SIGNALS, SIGNAL_ACCURACY_GROUPS, SIGNAL_ACCURACY,
        INITIAL_BELIEFS, INITIAL_GROUPS,
        INTERPRETATION_NETWORK, INTERPRETATION_SELF_WEIGHT, *AGENT_PARAMETERS)
    local_parameters: ClassVar[tuple[LocalParameter, ...]] = (
        *(_reading_parameter(k) for k in range(N_STATES.maximum)),
        LOCAL_SIGNAL_ACCURACY, LOCAL_P_INFORMED, LOCAL_P_MISINFORMED, LOCAL_TARGET,
        LOCAL_INTERPRETATION_SELF_WEIGHT, LOCAL_INTERPRETATION_WEIGHT,
    )
    description = r"""
        **The world.** As in the other learning models, the world is in one of $d$ states,
        $\theta^\ast,\theta^1,\dots,\theta^{d-1}$, and agent $i$ holds a belief $\mu_{i,t}(\theta)$
        over them. At each step an *informed* agent receives, with probability $p_I$, a private
        signal $\omega\in\{1,\dots,m\}$ generated by $\theta^\ast$. Each of the first $d$ signal
        values points at one state, and any extra values point at none (see the log-linear
        model for what a signal that points at a state means and what extra values do).

        **Interpretations.** Each agent also holds an *interpretation* of every hypothesis. For
        each state $\theta$ it is a probability distribution over the signals,
        $\ell_{i,t}(\omega\mid\theta)$, the probability that agent $i$ expects to observe signal
        $\omega$ if $\theta$ were the true state, with $\sum_\omega \ell_{i,t}(\omega\mid\theta)=1$.
        It is the likelihood the agent uses in Bayes' rule, and it says what evidence the agent
        expects each hypothesis to produce. Rodríguez Farrés and Cerquides (2026) treat it as an
        opinion: agents exchange it and revise it in conversation, but never test it against the
        data. In the paper any distribution with positive probability on every signal is allowed,
        and two agents may expect very different evidence from the same hypothesis.

        **Interpretations in the simulation.** To keep the settings simple, the platform builds
        each initial interpretation from one number per agent and state, the *reading*
        $a_i(\theta^k)$. Each of the first $d$ signals points at one state, and

        $$
        \ell_{i,0}(\omega\mid\theta^k) =
        \begin{cases} a_i(\theta^k) & \text{if } \omega \text{ points at } \theta^k,\\
        \big(1-a_i(\theta^k)\big)/(m-1) & \text{otherwise.} \end{cases}
        $$

        For example, with two signals, $a_i(\theta^\ast)=0.95$ and $a_i(\theta^1)=0.8$ give
        $\ell_{i,0}(\cdot\mid\theta^\ast)=(0.95,\,0.05)$ and
        $\ell_{i,0}(\cdot\mid\theta^1)=(0.2,\,0.8)$: the agent expects an effective vaccine to
        be almost perfect. This parametrisation is the platform's choice, not part of the model.
        With two signals it covers every interpretation, with more signals it is a special case.
        The likelihoods can be changed. The interpretation accuracy can be *homogeneous*, one $a$
        for every agent and state, or *heterogeneous*, an $a_i$ drawn for each agent from a
        distribution per group of agents. In the heterogeneous case each group draws either one
        $a_i$ for all of the agent's states or one reading $a_i(\theta^k)$ per state, for
        example a demanding one for $\theta^\ast$ and a loose one for $\theta^1$. The
        inspector can also give a single agent its own reading of each state. Pooling
        keeps this form, since the signals that do not point at $\theta^k$ stay equally likely,
        so every later interpretation, and the consensus $\ell^\ast$, has one reading per state
        too.

        **Data.** An interpretation is what an agent expects to observe. The data are what it does
        observe: its signals follow a distribution $f_i$ that need not match any of its
        interpretations. The *signal distribution* setting chooses $f_i$ in one of three ways.

        By default, $f_i$ is the agent's own initial interpretation of the state that generates
        its signals, $f_i=\ell_{i,0}(\cdot\mid\theta^\ast)$ for informed agents. The signal that
        points at $\theta^\ast$ then appears with probability $a_i(\theta^\ast)$, exactly as the
        agent expects. Everyone reads its own data correctly, which the paper calls the
        well-specified case (Sect. 7.2).

        With a *homogeneous data accuracy* $q$, the signal that points at the generating state
        appears with probability $q$ and the other $m-1$ signals share $1-q$ equally, whatever
        the agents expect. The two numbers describe different things: $q$ describes the data agents observe,
        while $a_i(\theta)$ is agent $i$'s opinion about what $\theta$ would produce. When $q \neq a_i(\theta^\ast)$, agent $i$ expects data it does not observe. In
        the rescue example both agents observe the signal that points at $\theta^\ast$ with
        probability $q = 0.6$. Agent 0 expects it with probability $0.7$ under $\theta^\ast$ and
        $0.3$ under $\theta^1$, agent 1 with $0.95$ and $0.2$. Measured by the Kullback-Leibler
        divergence, the data fit $\theta^\ast$ better in agent 0's reading and $\theta^1$ better
        in agent 1's.

        With a *heterogeneous data accuracy*, each agent's $q_i$ is drawn once, at the start,
        from a distribution per group of agents, so some agents can observe clearer data than
        others. This choice concerns the data only: the interpretation accuracy has its own
        homogeneous or heterogeneous choice, described above. In every case the inspector can give an informed or misinformed agent its own $q_i$.

        **Two networks.** Beliefs are pooled over the belief network $A$, the platform's trust
        weights. Interpretations are pooled over the interpretation network $A'$, which uses the
        same ties with the same or different weights (Network section and inspector). Someone may
        adopt a neighbour's reading of the evidence while ignoring its conclusions, or the
        reverse.

        **Update rule.** At every step $t$, each agent first takes the weighted geometric mean of
        its own and its neighbours' interpretations over $A'$ (eq. (S1)):

        $$
        \ell_{i,t}(\omega\mid\theta) = \frac{\prod_j \ell_{j,t-1}(\omega\mid\theta)^{a'_{ij}}}
        {\sum_{\omega'}\prod_j \ell_{j,t-1}(\omega'\mid\theta)^{a'_{ij}}}.
        $$

        It then pools beliefs over $A$ and updates the result with Bayes' rule on its new signal,
        if any, read through the interpretation it has just formed (eqs. (S2)-(S3)):

        $$
        \log \mu_{i,t}(\theta) = \sum_j a_{ij}\log\mu_{j,t-1}(\theta) +
        \iota_{i,t}\log \ell_{i,t}(\omega_{i,t}\mid\theta) - \text{normalisation}.
        $$

        The belief step is the log-linear rule of Molavi et al. (2018), with the pooled
        interpretation in place of a fixed likelihood. The interpretation step uses no signal and
        no belief. With $A' = I$ every agent keeps $\ell_{i,0}$, and the model becomes log-linear
        learning with fixed likelihoods that may differ between agents (Sect. 3.4).

        **What the paper proves.** Assume $A$ and $A'$ are strongly connected and aperiodic, and
        that every interpretation, belief and data distribution gives positive probability to every
        value. Let $\pi'$ and $\pi$ be the stationary distributions of $A'$ and $A$: $\pi'_j$
        measures how much agent $j$'s interpretation reaches the others, directly or through
        others, and $\pi_j$ the same for its belief. Every agent's interpretation converges,
        geometrically fast, to the same consensus (Thm. 4.4)

        $$
        \ell^\ast(\omega\mid\theta) \propto \prod_j \ell_{j,0}(\omega\mid\theta)^{\pi'_j}.
        $$

        Each hypothesis is then scored by its *group confidence*
        $C(\theta) = -\sum_i \pi_i\, D_{\mathrm{KL}}\big(f_i\,\|\,\ell^\ast(\cdot\mid\theta)\big)$
        (Def. 5.2), where $D_{\mathrm{KL}}$ is the Kullback-Leibler divergence. Beliefs in every
        hypothesis $\theta$ below the highest score go to 0 with probability one, exponentially
        fast: $\tfrac1t\log\big(\mu_{i,t}(\theta)/\mu_{i,t}(\theta')\big) \to C(\theta) -
        C(\theta')$ for any $\theta'$ with the highest score (Thm. 5.4). When one hypothesis has the highest score, everyone comes to believe it
        (Cor. 5.5). It need not be $\theta^\ast$. The outcome is what a single agent would learn
        from the pooled data $\bar f=\sum_i \pi_i f_i$ read through $\ell^\ast$ (Prop. 6.1). The
        interpretation network decides what each hypothesis predicts, and the belief network
        decides whose data are held against those predictions.

        **Sharing interpretations or keeping them private.** The paper compares the model with
        $A' = I$, where only beliefs are shared. If every agent starts with a reading of
        $\theta^\ast$ that matches its own data, sharing never makes the population learn
        $\theta^\ast$ when belief-only learning does not (Prop. 7.7). When all agents observe the
        same distribution, the population still learns $\theta^\ast$ apart from degenerate cases
        (Prop. 7.6). When their data differ, sharing can make it lose $\theta^\ast$ (Prop. 7.8).
        Now let every interpretation agree with the definition of its hypothesis, but let some
        agents misread their own data: on those data their reading favours a wrong state. Sharing
        can then rescue the population, when an accurate reading dominates $A'$, or corrupt it,
        when a misreading does (Thm. 7.12). In both cases no agent observes false data. What
        spreads is a way of reading the data.

        **Beyond the original model.** In the paper every agent observes a signal at every step and
        any interpretation is allowed. Here informed agents receive signals with probability $p_I$
        (or their own $p_i$) and regular agents receive none, although they still hold and share
        interpretations. Initial interpretations are built from one reading per state, as
        described above. $A'$ is built from the ties on the canvas, so a tie with trust weight 0 can
        belong to $A'$ only. Misinformed agents observe signals generated by their target state.

        **Stubborn agents.** Stubbornness is set per network. An agent *stubborn in beliefs* (the
        stubborn role) keeps its belief, receives no signals and listens to nobody in $A$, so its
        row of $A$ is $e_i$; it still pools interpretations over $A'$ and passes them on. An agent
        *stubborn in interpretations*, of any role, keeps $\ell_{i,0}$ and listens to nobody in
        $A'$, so its row of $A'$ is $e_i$; it still pools beliefs and, if it receives signals, reads
        them with $\ell_{i,0}$. In both cases the agent is still heard. The paper's results cover
        neither case. If every other agent hears a single agent stubborn in interpretations,
        directly or through others, $A'^t$ still converges and $\ell^\ast$ is that agent's
        interpretation; with two or more, interpretations need not reach a consensus.

        **Predictions in the Theory tab.** Without agents stubborn in beliefs, the tab computes $\ell^\ast$
        and, for each wrong state, the rate $D_k = C(\theta^\ast) - C(\theta^k)$, with which the
        log-ratio $\log\big(\mu_{i,t}(\theta^\ast)/\mu_{i,t}(\theta^k)\big)$ grows. Each agent's
        data are weighted by its signal frequency, $C(\theta) = -\sum_i \pi_i\,p_i\,
        D_{\mathrm{KL}}\big(f_i\,\|\,\ell^\ast(\cdot\mid\theta)\big)$, since a step without a
        signal changes nothing. This weighting is the platform's extension, as in the log-linear
        model. The tab also gives the rates with interpretations kept private, computed with each
        agent's own $\ell_{i,0}$ (the paper's $C^{NS}$, Def. 7.1).
        """
    insights = (
        r"Open *Sharing interpretations can hurt*. Fifty agents form two communities that read "
        r"their own data correctly but observe different data. The large community (agents 0 to "
        r"39) leads the belief network and the small one (agents 40 to 49) the interpretation "
        r"network. Everyone comes to believe $\theta^1$. Set the interpretation network to *None* "
        r"and everyone learns $\theta^\ast$. The paper shows this with one agent per community "
        r"(Sect. 7.2).",
        r"Open *Shared interpretations rescue a misreading population*. Everyone observes the same "
        r"kind of data. The large community, which leads the belief network, misreads them. With "
        r"interpretations kept private everyone learns $\theta^1$. Sharing them spreads the small "
        r"community's accurate reading and everyone learns $\theta^\ast$. *Shared "
        r"interpretations corrupt an accurate population* swaps the two readings and reverses the "
        r"outcome (Thm. 7.12).",
        r"The Theory tab shows the consensus interpretation $\ell^\ast$ and the rates with and "
        r"without sharing. In the rescue example they are about $+0.16$ and $-0.14$ per step, the "
        r"values of the paper's two-agent example. The rates depend on how much weight each "
        r"community has in each network, not on its number of agents.",
        r"In the corruption example the small community leads the interpretation network only "
        r"through its interpretation self-confidence (600). Select agents 40 to 49 and clear it, so "
        r"that they take the scenario value 1. The small community's weight in $A'$ falls from "
        r"about 0.9 to under 0.1, the rate against $\theta^1$ becomes about $+0.16$, and in runs of "
        r"2000 steps everyone learns $\theta^\ast$ in all of 20 seeds (this platform's "
        r"simulations). Nothing changed in the data or in the belief network.",
    )
    references = (RC_2026, MTJ_2018)
    channels = (BELIEFS, INTERPRETATIONS)

    @classmethod
    def uses_ties(cls, channel: Channel, params: Mapping[str, Any]) -> bool:
        return channel != INTERPRETATIONS or params.get(INTERPRETATION_NETWORK.key, SAME) != PRIVATE

    # The state holds, per agent, the log-beliefs (columns 0..d-1) and, per state θᵏ, the
    # log-odds of its interpretation, log ℓ(ω_k|θᵏ) − log ℓ(ω|θᵏ) for ω not pointing at θᵏ
    # (columns d..2d-1). Geometric pooling keeps the reading form, so the log-odds pool
    # linearly and determine the interpretation.

    def prepare(self) -> None:
        n, d, m = self.population.n_agents, self.params["n_states"], self.params["n_signals"]
        roles = self.population.roles
        self.prepare_targets()
        scenario = self.scenario_readings(d)
        readings = np.column_stack([self.agent_values(f"reading_{k}", scenario[:, k])
                                    for k in range(d)]).astype(float)
        self.initial_log_interpretations = np.log(np.stack([reading_table(r, m) for r in readings]))
        self.initial_odds = reading_odds(readings, m)
        self.source_states = np.where(roles == MISINFORMED, self.targets, TRUE_STATE)
        if self.params[SIGNALS.key] == MATCHED:
            scenario = readings[np.arange(n), self.source_states]
        else:
            scenario = self.scenario_accuracies(SIGNAL_ACCURACY.key, SIGNAL_ACCURACY_GROUPS.key,
                                                self.params[SIGNALS.key] == CUSTOM)
        accuracy = self.agent_values(LOCAL_SIGNAL_ACCURACY.key, scenario)
        # f_i: the signal pointing at the source state has probability q_i, the others share the rest.
        self.data = np.repeat(((1.0 - accuracy) / (m - 1))[:, None], m, axis=1)
        self.data[np.arange(n), self.source_states] = accuracy
        self.arrival_probs = self.arrival_probabilities()
        self.interpretation_weights = self.interpretation_matrix()

    def scenario_readings(self, d: int) -> np.ndarray:
        """Reading a_i(θᵏ) of every agent (rows) and state (columns) before own values."""
        drawn = self.params[READINGS.key] == CUSTOM
        if drawn and self.plans[READING_GROUPS.key].mode == EACH_STATE:
            return np.column_stack([
                self.custom_values(READING_GROUPS.key, ACCURACY_STREAM, READING_GROUPS.key, target=k)[:, 0]
                for k in range(d)])
        accuracy = self.scenario_accuracies(READING.key, READING_GROUPS.key, drawn)
        return np.repeat(accuracy[:, None], d, axis=1)

    def interpretation_matrix(self) -> np.ndarray | None:
        """Row-stochastic A', or ``None`` when interpretations stay private (A' = I).

        Agents stubborn in interpretations listen to nobody, so they keep their interpretation.
        """
        mode = self.params["interpretation_network"]
        if mode == PRIVATE:
            return None
        network = self.channel_network(INTERPRETATIONS)
        n = network.n_agents
        ties = [(u, v) for u, v, _ in network.edges]
        if mode == SAME:
            weights = np.array([w for _, _, w in network.edges], dtype=float)
            own = np.array(network.self_weights, dtype=float)
        else:
            own = np.full(n, self.params["interpretation_self_weight"])
            if mode == EQUAL or not ties:
                weights = np.ones(len(ties))
            else:
                pairs = self.streams.get(INTERPRETATION_TRUST).uniform(0.1, 1.0, (n, n))
                sources, targets = np.asarray(ties, dtype=int).T
                weights = pairs[sources, targets]
        own = self.agent_values(LOCAL_INTERPRETATION_SELF_WEIGHT.key, own)
        local = self.population.tie_params
        edges = [(u, v, float(local.get((u, v), {}).get(LOCAL_INTERPRETATION_WEIGHT.key, w)))
                 for (u, v), w in zip(ties, weights, strict=True)]
        self.record_tie_values(LOCAL_INTERPRETATION_WEIGHT.key, ties, [w for _, _, w in edges])
        self.interpretation_network = Network(n, edges=edges, self_weights=[float(s) for s in own])
        return self.interpretation_network.influence_matrix()

    def effective_networks(self) -> dict[str, Network]:
        networks = super().effective_networks()
        if self.interpretation_weights is None:  # A' = I
            networks[INTERPRETATIONS.key] = Network(self.population.n_agents)
        else:
            networks[INTERPRETATIONS.key] = self.interpretation_network
        return networks

    def export_series(self, states: np.ndarray) -> dict[str, np.ndarray]:
        series = super().export_series(states)
        for k in range(self.params["n_states"]):  # ℓ(ω|θᵏ) of the signal pointing at θᵏ
            series[f"interpretation_state_{k}"] = self.observable(states, self.interpretation_index(k, k))
        return series

    def initial_state(self) -> np.ndarray:
        return np.hstack([super().initial_state(), self.initial_odds])

    def signal_log_likelihoods(self, odds: np.ndarray) -> np.ndarray:
        """Row i holds log ℓ_i,t(ω_i|·) for agents that got a signal, zeros otherwise.

        ``odds`` are the interpretations' log-odds. Every agent draws an arrival and a signal
        uniform each step, used or not.
        """
        n, d = self.population.n_agents, self.params["n_states"]
        update = np.zeros((n, d))
        arrivals, uniforms = self.rng.random(n), self.rng.random(n)
        active = np.flatnonzero(arrivals < self.arrival_probs)
        if active.size:
            cumulative = np.cumsum(self.data[active], axis=1)
            cumulative[:, -1] = 1.0  # no rounding gap at the top
            signals = (uniforms[active, None] < cumulative).argmax(axis=1)
            update[active] = odds_likelihood(odds[active], self.params["n_signals"],
                                             signals[:, None] == np.arange(d))
        return update

    def step(self, state: np.ndarray, t: int) -> np.ndarray:
        """One update (S1)-(S3)."""
        beliefs, odds = np.hsplit(state, 2)
        if self.interpretation_weights is not None:
            odds = self.interpretation_weights @ odds
        new = log_normalize(self.weights @ beliefs + self.signal_log_likelihoods(odds))
        new[self.stubborn] = beliefs[self.stubborn]
        return np.hstack([new, odds])

    # Observables: the beliefs (indices 0..d-1, summarised at every step), then
    # ℓ_i,t(ω|θ) for every state and signal (plotting only, see ``interpretation_index``).

    def log_beliefs(self, states: np.ndarray) -> np.ndarray:
        return states[..., :self.params["n_states"]]

    def data_probability(self, signal: int) -> np.ndarray:
        """f_i(ω) of signal ``signal`` per agent; NaN for agents that receive no signals."""
        return np.where(self.arrival_probs > 0, self.data[:, signal], np.nan)

    def log_interpretations(self, states: np.ndarray) -> np.ndarray:
        """log ℓ_i(ω|θ) held in ``states``, shape ``(..., n_agents, n_states, n_signals)``."""
        d, m = self.params["n_states"], self.params["n_signals"]
        return odds_likelihood(states[..., d:, None], m, np.eye(d, m, dtype=bool))

    def interpretation_index(self, state: int, signal: int) -> int:
        """Observable index of ℓ_i,t(ω|θ) for signal ``signal`` and state ``state``."""
        return self.params["n_states"] + state * self.params["n_signals"] + signal

    def observable(self, states: np.ndarray, index: int = TRUE_STATE) -> np.ndarray:
        d, m = self.params["n_states"], self.params["n_signals"]
        if index < d:
            return super().observable(states, index)
        state, signal = divmod(index - d, m)
        return np.exp(odds_likelihood(states[..., d + state], m, signal == state))

    def observable_label_of(self, index: int = TRUE_STATE) -> str:
        d = self.params["n_states"]
        if index < d:
            return super().observable_label_of(index)
        state, signal = divmod(index - d, self.params["n_signals"])
        return f"Interpretation ℓ(ω{signal + 1}|{state_label(state)})"
