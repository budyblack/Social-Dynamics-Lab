"""Asymptotic predictions for log-linear learning with a time-invariant network.

For every wrong state θᵏ the log-belief ratio φᵢᵏ = log μᵢ(θ*) / μᵢ(θᵏ) follows the
exact linear recursion φ_{t+1} = A φ_t + ξ_{t+1}, where E[ξᵢ] = hᵢᵏ is the expected
log-likelihood ratio of agent i's signal, times its signal frequency. Two regimes:

* stubborn agents S present and heard by everyone (ρ(A_UU) < 1): φ_U keeps fluctuating
  and its time average converges to φ_U* = (I − A_UU)⁻¹ (A_US φ_S + h_U);
* no stubborn agents and a single closed group: φᵢ,t / t → D_k = vᵀhᵏ for every i,
  with v the left Perron vector of A; everyone learns iff D_k > 0 for every k.

With informed agents only and a strongly connected network, min_k D_k is the learning rate of Molavi, Tahbaz-Salehi &
Jadbabaie (2018, Thm. 8) for constant weights. Negative h (misinformed agents) and the
stubborn steady state are derivations of this platform from the same recursion; neither
appears in that paper (the steady state is the analogue of Acemoglu et al. 2013, Thm. 3).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..models.social_learning import TRUE_STATE, LogLinearSocialLearning
from ..simulation import SimulationResult

TAIL_FRACTION = 0.5
DRIFT_TOLERANCE = 1e-9
TRANSIENT_FACTOR = 5  # warn if the tail starts before 5 / (1 − ρ) steps


@dataclass
class TheoryReport:
    """Theory vs simulation for the non-stubborn agents ``agents``.

    Per-wrong-state quantities are dicts keyed by k ∈ ``wrong_states`` (1 … d−1), with
    one value per entry of ``agents``:

    * ``steady_state``: ``predicted_phi[k]`` = φ*ᵏ (expected log-ratio) and
      ``empirical_phi[k]`` = time average of φᵏ over the tail of the run;
      ``predicted_belief`` / ``empirical_belief`` = μ(θ*) computed from these log-ratios
      (same transform on both sides); ``belief_std`` = std of μᵢ(θ*) over the tail.
    * ``learning`` / ``mislearning`` / ``boundary``: ``predicted_phi[k]`` = D_k for every
      agent and ``empirical_phi[k]`` = φᵢ,Tᵏ / T; ``drift[k]`` = D_k;
      ``predicted_belief`` = long-run limit of μ(θ*) (1, 0 or NaN) and
      ``empirical_belief`` = μ(θ*) at the final step.

    ``worst_state`` is the wrong state that matters most: the one with the smallest D_k
    (it decides the regime and, if D_k < 0, is the state society comes to believe), or in
    steady state the one with the smallest average predicted log-ratio φ*ᵏ.
    """

    applicable: bool
    message: str
    regime: str = ""
    agents: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    wrong_states: list[int] = field(default_factory=list)
    worst_state: int | None = None
    predicted_phi: dict[int, np.ndarray] = field(default_factory=dict)
    empirical_phi: dict[int, np.ndarray] = field(default_factory=dict)
    predicted_belief: np.ndarray = field(default_factory=lambda: np.array([]))
    empirical_belief: np.ndarray = field(default_factory=lambda: np.array([]))
    belief_std: np.ndarray = field(default_factory=lambda: np.array([]))
    drift: dict[int, float] = field(default_factory=dict)
    spectral_radius: float | None = None
    # Shared-interpretations model only: rates with interpretations kept private (A' = I) and the
    # consensus interpretation ℓ*, shape (states, signals); None when interpretations stay private.
    benchmark_drift: dict[int, float] = field(default_factory=dict)
    consensus: np.ndarray | None = None


def expected_drift(model: LogLinearSocialLearning, wrong_state: int) -> np.ndarray:
    """hᵢ = pᵢ Σ_ω ℓᵢ(ω|sourceᵢ) [log ℓᵢ(ω|θ*) − log ℓᵢ(ω|θᵏ)]."""
    agents = np.arange(len(model.source_states))
    source = model.likelihoods[agents, model.source_states]
    log_ratio = model.log_likelihoods[:, TRUE_STATE] - model.log_likelihoods[:, wrong_state]
    return model.arrival_probs * (source * log_ratio).sum(axis=1)


def stationary_distribution(matrix: np.ndarray) -> np.ndarray | None:
    """Unique stationary distribution v (vᵀA = vᵀ, Σv = 1), or None if not unique."""
    n = len(matrix)
    system = matrix.T - np.eye(n)
    if np.linalg.matrix_rank(system, tol=1e-9) < n - 1:
        return None
    lhs = np.vstack([system, np.ones(n)])
    rhs = np.append(np.zeros(n), 1.0)
    return np.linalg.lstsq(lhs, rhs, rcond=None)[0]


def _belief_from_phi(phi: dict[int, np.ndarray]) -> np.ndarray:
    """μ(θ*) = 1 / (1 + Σₖ exp(−φᵏ))."""
    return 1.0 / (1.0 + sum(np.exp(-np.clip(v, -700, 700)) for v in phi.values()))


def analyze(result: SimulationResult, tail_fraction: float = TAIL_FRACTION) -> TheoryReport:
    """Compare the asymptotic theory with the simulated trajectory."""
    model = result.model
    if not isinstance(model, LogLinearSocialLearning):
        return TheoryReport(
            False, "Theoretical predictions are available only for the log-linear and "
                   "shared-interpretations learning models.")
    if model.params["mixing_decay"] != 0:
        return TheoryReport(
            False, "The predictions assume constant network weights: set the mixing decay γ to 0.")

    weights = model.weights
    stubborn = model.stubborn
    agents = np.flatnonzero(~stubborn)
    if agents.size == 0:
        return TheoryReport(False, "Every agent is stubborn, so there is nothing to predict.")
    wrong_states = list(range(1, model.params["n_states"]))
    log_states = result.states
    n_tail = max(1, round(tail_fraction * len(log_states)))
    tail = log_states[-n_tail:]

    def ratio(states: np.ndarray, k: int) -> np.ndarray:
        return states[..., TRUE_STATE] - states[..., k]

    drifts = {k: expected_drift(model, k) for k in wrong_states}

    if stubborn.any():
        a_uu = weights[np.ix_(agents, agents)]
        a_us = weights[np.ix_(agents, np.flatnonzero(stubborn))]
        radius = float(np.max(np.abs(np.linalg.eigvals(a_uu))))
        if radius >= 1 - 1e-9:
            return TheoryReport(
                False,
                "Some agents are not influenced, even indirectly, by any stubborn agent "
                f"(ρ(A_UU) = {radius:.3f}), so the steady-state formula does not apply to them; "
                "they behave as in a network without stubborn agents (they may learn, mislearn "
                "or stay undecided).",
                spectral_radius=radius,
            )
        system = np.eye(agents.size) - a_uu
        predicted = {
            k: np.linalg.solve(system, a_us @ ratio(log_states[0, stubborn], k) + drifts[k][agents])
            for k in wrong_states
        }
        empirical = {k: ratio(tail[:, agents], k).mean(axis=0) for k in wrong_states}
        belief_std = np.exp(tail[:, agents, TRUE_STATE]).std(axis=0)
        percent = round(tail_fraction * 100)
        message = (
            "Stubborn agents keep the log-belief ratios φ bounded: beliefs never settle, they "
            "fluctuate around a steady state. For each wrong state the theory predicts the "
            "average log-ratio φ* = (I − A_UU)⁻¹ (A_US φ_S + h_U) (a derivation of this platform, "
            f"not a result of Molavi et al. 2018). Simulated values are averages of φ over the last "
            f"{percent}% of the run; predicted and simulated beliefs are both computed from these "
            "log-ratios, μ(θ*) = 1 / (1 + Σₖ e^(−φᵏ)). Over that window individual beliefs still "
            f"vary, with a standard deviation of up to {belief_std.max():.2f}."
        )
        tail_start = int(result.times[-n_tail])
        transient = TRANSIENT_FACTOR / (1.0 - radius)
        if tail_start < transient:
            message += (
                f" The averaging window starts at step {tail_start}, but beliefs need about "
                f"{transient:.0f} steps to forget their starting point; run longer for a reliable "
                "comparison."
            )
        return TheoryReport(
            True,
            message,
            regime="steady_state",
            agents=agents,
            wrong_states=wrong_states,
            worst_state=min(wrong_states, key=lambda k: float(predicted[k].mean())),
            predicted_phi=predicted,
            empirical_phi=empirical,
            predicted_belief=_belief_from_phi(predicted),
            empirical_belief=_belief_from_phi(empirical),
            belief_std=belief_std,
            spectral_radius=radius,
        )

    centrality = stationary_distribution(weights)
    if centrality is None:
        return TheoryReport(
            False,
            "At least two groups of agents listen only to members of their own group, so there is "
            "no single learning rate. Connect these groups to get a prediction.",
        )
    drift = {k: float(centrality @ drifts[k]) for k in wrong_states}
    horizon = max(1, int(result.times[-1]))
    worst_state = min(wrong_states, key=drift.get)
    worst = drift[worst_state]
    if worst > DRIFT_TOLERANCE:
        regime, outcome = "learning", 1.0
    elif worst < -DRIFT_TOLERANCE:
        regime, outcome = "mislearning", 0.0
    else:
        regime, outcome = "boundary", np.nan
    return TheoryReport(
        True,
        "Without stubborn agents, every agent's log-belief ratio φᵏ against wrong state θᵏ grows "
        "linearly at the common rate D_k = Σᵢ vᵢ hᵢᵏ (v: eigenvector centrality). Everyone learns "
        "the truth only if D_k > 0 for every wrong state, so the smallest rate decides (here "
        f"θ{worst_state}). With informed agents only and a strongly connected network, this is the learning rate of Molavi et al. "
        "(2018, Thm. 8); with misinformed agents it is this platform's own extension. Simulated "
        "rates are φᵢ,T / T at the final step; random fluctuations around D_k shrink like 1/√T, "
        "so longer runs agree more closely.",
        regime=regime,
        agents=agents,
        wrong_states=wrong_states,
        worst_state=worst_state,
        predicted_phi={k: np.full(agents.size, d) for k, d in drift.items()},
        empirical_phi={k: ratio(log_states[-1, agents], k) / horizon for k in wrong_states},
        predicted_belief=np.full(agents.size, outcome),
        empirical_belief=result.observable[-1, agents],
        drift=drift,
    )
