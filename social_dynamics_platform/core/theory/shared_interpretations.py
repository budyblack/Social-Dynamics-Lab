"""Asymptotic predictions for social learning with shared interpretations.

Interpretations converge to the consensus ℓ*(·|θ) ∝ Πⱼ ℓⱼ,₀(·|θ)^π'ⱼ, with π' the stationary
distribution of A' (Rodríguez Farrés & Cerquides 2026, Thm. 4.4). The log-belief ratio
φᵢᵏ = log μᵢ(θ*) / μᵢ(θᵏ) then grows at the rate D_k = C(θ*) − C(θᵏ) for every agent (Thm. 5.4),
with group confidence C(θ) = −Σᵢ πᵢ pᵢ D_KL(fᵢ ‖ ℓ*(·|θ)) and π the stationary distribution of A.
The factor pᵢ (signal frequency) is this platform's extension, the paper has pᵢ = 1. The
benchmark rates use each agent's own ℓᵢ,₀ instead of ℓ* (the paper's C^NS, Def. 7.1).
"""

from __future__ import annotations

import numpy as np

from ..channels import INTERPRETATIONS
from ..models.shared_interpretations import SharedInterpretationLearning
from ..models.social_learning import TRUE_STATE, log_normalize, state_label
from ..simulation import SimulationResult
from .log_linear import DRIFT_TOLERANCE, TheoryReport, stationary_distribution

UNIT_TOLERANCE = 1e-9


def consensus_interpretation(log_interpretations: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """ℓ*(ω|θ) ∝ Πⱼ ℓⱼ(ω|θ)^weightsⱼ, shape (states, signals)."""
    return np.exp(log_normalize(np.tensordot(weights, log_interpretations, axes=1)))


def converges(matrix: np.ndarray) -> bool:
    """Whether Mᵗ → 1πᵀ: eigenvalue 1 is simple and no other eigenvalue has modulus 1."""
    return int(np.sum(np.abs(np.linalg.eigvals(matrix)) > 1 - UNIT_TOLERANCE)) == 1


def agent_drifts(model: SharedInterpretationLearning, log_interpretations: np.ndarray,
                 wrong_state: int) -> np.ndarray:
    """hᵢ = pᵢ Σ_ω fᵢ(ω) [log ℓᵢ(ω|θ*) − log ℓᵢ(ω|θᵏ)] for tables of shape (agents, states, signals)."""
    log_ratio = log_interpretations[:, TRUE_STATE] - log_interpretations[:, wrong_state]
    return model.arrival_probs * (model.data * log_ratio).sum(axis=1)


def analyze(result: SimulationResult) -> TheoryReport:
    """Compare the asymptotic theory with the simulated trajectory."""
    model = result.model
    if not isinstance(model, SharedInterpretationLearning):
        return TheoryReport(False, "This analysis applies only to the shared-interpretations model.")
    if model.stubborn.any():
        return TheoryReport(
            False, "The paper's results assume that every agent updates its belief, so they do "
                   "not cover agents stubborn in beliefs.")
    centrality = stationary_distribution(model.weights)
    if centrality is None:
        return TheoryReport(
            False, "At least two groups of agents listen only to members of their own group in the "
                   "belief network, so there is no single learning rate. Connect these groups to "
                   "get a prediction.")
    shared = model.interpretation_weights
    if shared is not None and not converges(shared):
        return TheoryReport(
            False, "In the interpretation network, at least two groups of agents listen only to "
                   "their own group (two agents stubborn in interpretations are two such groups), or "
                   "influence goes round in a cycle without any agent weighing its own "
                   "interpretation. Interpretations then need not reach a consensus, which the "
                   "predictions require.")

    initial = model.initial_log_interpretations
    wrong_states = list(range(1, model.params["n_states"]))
    benchmark = {k: float(centrality @ agent_drifts(model, initial, k)) for k in wrong_states}
    if shared is None:
        consensus, drift = None, benchmark
    else:
        consensus = consensus_interpretation(initial, stationary_distribution(shared))
        pooled = np.broadcast_to(np.log(consensus), initial.shape)
        drift = {k: float(centrality @ agent_drifts(model, pooled, k)) for k in wrong_states}

    worst_state = min(wrong_states, key=drift.get)
    worst = drift[worst_state]
    if worst > DRIFT_TOLERANCE:
        regime, outcome = "learning", 1.0
    elif worst < -DRIFT_TOLERANCE:
        regime, outcome = "mislearning", 0.0
    else:
        regime, outcome = "boundary", np.nan
    agents = np.arange(model.population.n_agents)
    horizon = max(1, int(result.times[-1]))
    final = model.log_beliefs(result.states[-1])
    fixed = model.population.stubborn_in(INTERPRETATIONS).any() and shared is not None
    return TheoryReport(
        True,
        _message(shared is not None, worst_state, fixed),
        regime=regime,
        agents=agents,
        wrong_states=wrong_states,
        worst_state=worst_state,
        predicted_phi={k: np.full(agents.size, d) for k, d in drift.items()},
        empirical_phi={k: (final[:, TRUE_STATE] - final[:, k]) / horizon for k in wrong_states},
        predicted_belief=np.full(agents.size, outcome),
        empirical_belief=result.observable[-1],
        drift=drift,
        benchmark_drift=benchmark if shared is not None else {},
        consensus=consensus,
    )


def _message(shared: bool, worst_state: int, fixed: bool = False) -> str:
    """Explanation shown with the prediction."""
    reading, source = ("ℓ*(·|θ)", "Thm. 5.4") if shared else ("ℓᵢ,₀(·|θ)", "Thm. 5.4 and Remark 7.2")
    rates = (
        "Every agent's log-belief ratio φᵏ against wrong state θᵏ grows at the common rate "
        f"D_k = C(θ*) − C(θᵏ), where C(θ) = −Σᵢ πᵢ pᵢ D_KL(fᵢ ‖ {reading}) is the group confidence "
        f"of θ and π the stationary distribution of the belief network ({source}). The signal "
        "frequency pᵢ is this platform's extension, the paper has pᵢ = 1. Everyone learns the "
        "truth only if D_k > 0 for every wrong state, so the smallest rate decides (here "
        f"{state_label(worst_state)}). "
    )
    simulated = ("Simulated rates are φᵢ,T / T at the final step. Random fluctuations around D_k "
                 "shrink like 1/√T, so longer runs agree more closely.")
    if not shared:
        return ("Interpretations stay private, so each agent reads its signals with its own initial "
                "interpretation ℓᵢ,₀. " + rates + simulated)
    stubborn = ("Here one agent is stubborn in interpretations and every other agent hears it, "
                "so ℓ* is its interpretation. The paper assumes a strongly connected interpretation "
                "network; the prediction uses only that interpretations converge, which holds here "
                "(this platform's extension). ") if fixed else ""
    return ("Interpretations converge to the consensus ℓ*, a weighted geometric mean of the initial "
            "ones with weights given by the stationary distribution of the interpretation network "
            "(Thm. 4.4). " + stubborn + rates + "The rates without sharing use each agent's own ℓᵢ,₀ instead "
            "(the paper's C^NS, Def. 7.1). " + simulated + " In a short run they also include the "
            "time interpretations take to agree.")
