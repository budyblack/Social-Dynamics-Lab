"""Shared utilities for stub_misinf_adj_t_invariant module."""
from typing import Dict, Optional, Tuple
import numpy as np
from ..shared_utils import (
    compute_phi_info,
    compute_phi_stub,
    compute_resolvent,
    select_stubborn_indices_for_comparison,
)


def _compute_signal_terms(inf_bias: float, n_signals: int) -> Tuple[float, float, float]:
    """Compute KL-based signal terms from the anchor-signal likelihood model.

    Args:
        inf_bias: Bias probability for the anchor signal of informative agents.
        n_signals: Total number of signals.

    Returns:
        h_info: KL(l^{θ*} ‖ l^{θ^k}) for informative agents (same for all k ≠ θ*
                by the symmetric anchor structure).
        h_w_k:  KL(l^{θ^w} ‖ l^{θ^k}) for malicious agents when θ^w ≠ θ^k and
                θ^k is a default-bias state.
        h_w_t:  KL(l^{θ^w} ‖ l^{θ*}) for malicious agents (≡ h_i^{(w_i,*)}).
    """
    h_info = (1 - n_signals * inf_bias) / (n_signals - 1) * np.log(
        (1 - inf_bias) / (inf_bias * (n_signals - 1))
    )

    h_w = min(0.9, 2 * inf_bias)
    h_t = max(0.1, inf_bias / 2)
    q_w = (1 - h_w) / (n_signals - 1)

    h_w_k = (
        (n_signals - 2) * q_w * np.log((1 - h_w) / (1 - inf_bias))
        + q_w * np.log((1 - h_w) / (inf_bias * (n_signals - 1)))
        + h_w * np.log((h_w * (n_signals - 1)) / (1 - inf_bias))
    )
    h_w_t = (
        (n_signals - 2) * q_w * np.log((1 - h_w) / (1 - h_t))
        + q_w * np.log((1 - h_w) / (h_t * (n_signals - 1)))
        + h_w * np.log((h_w * (n_signals - 1)) / (1 - h_t))
    )

    return h_info, h_w_k, h_w_t


def _get_agent_groups(config: Dict, params: Dict) -> Dict:
    """Extract agent group indices from config."""
    all_indices = np.arange(config["adjacency"].shape[0])
    informative_indices = np.asarray(config.get("informative_indices", []), dtype=int)
    malicious_indices = np.asarray(config.get("malicious_indices", []), dtype=int)
    stubborn_indices = np.asarray(config.get("stubborn_indices", []), dtype=int)
    non_stubborn_indices = np.array(
        [i for i in all_indices if i not in set(stubborn_indices.tolist())],
        dtype=int,
    )

    return {
        "all_indices": all_indices,
        "informative_indices": informative_indices,
        "malicious_indices": malicious_indices,
        "stubborn_indices": stubborn_indices,
        "non_stubborn_indices": non_stubborn_indices,
    }


def _compute_resolvent_with_validation(
    adjacency_matrix, non_stubborn_indices
) -> Tuple[Optional[np.ndarray], Optional[float], Optional[str]]:
    """Compute resolvent with error handling and validation.
    
    Returns:
        Tuple of (resolvent, spectral_radius, error_message).
        If successful, error_message is None.
        If failed, resolvent and spectral_radius are None.
    """
    try:
        resolvent, spectral_radius = compute_resolvent(adjacency_matrix, non_stubborn_indices)
        return resolvent, spectral_radius, None
    except np.linalg.LinAlgError as e:
        return None, None, f"(I - A_VV) is not invertible! Check that ρ(A_VV) < 1."


def _compute_theoretical_beliefs_for_state(
    config: Dict,
    params: Dict,
    comparison_wrong_state: int,
    resolvent: np.ndarray,
) -> Dict:
    """Compute phi values (informative, malicious, stub) for a given comparison wrong state.
    
    Args:
        config: Configuration dict containing adjacency, agent indices, and wrong state choices.
        params: Parameter dict containing n_states, n_signals, biases.
        comparison_wrong_state: Wrong state index to compute phi for.
        resolvent: Pre-computed resolvent matrix (I - A_VV)^-1.
    
    Returns:
        Dict with keys:
        - phi_info: Informative contributions
        - phi_malicious_positive: Malicious positive contributions  
        - phi_malicious_negative: Malicious negative contributions
        - phi_stub: Stubborn contributions
        - phi_theoric: Total phi values
    """
    groups = _get_agent_groups(config, params)
    informative_indices = groups["informative_indices"]
    malicious_indices = groups["malicious_indices"]
    non_stubborn_indices = groups["non_stubborn_indices"]
    
    n_states = int(params["n_states"])
    n_signals = int(params["n_signals"])
    inf_bias = float(params["informative_bias"])
    stub_bias = float(params["stubborn_bias"])

    h_info, h_w_k, h_w_t = _compute_signal_terms(inf_bias, n_signals)
    
    index_to_pos = {agent_idx: pos for pos, agent_idx in enumerate(non_stubborn_indices)}

    phi_info = compute_phi_info(non_stubborn_indices, informative_indices, resolvent, h_info)

    phi_malicious_positive = {int(a): 0.0 for a in non_stubborn_indices}
    phi_malicious_negative = {int(a): 0.0 for a in non_stubborn_indices}
    
    malicious_wrong_state_choices = np.asarray(
        config.get("malicious_wrong_state_choices", []),
        dtype=int,
    )
    malicious_wrong_state_map = {
        int(agent): int(wrong)
        for agent, wrong in zip(malicious_indices, malicious_wrong_state_choices)
    }
    
    for i in non_stubborn_indices:
        i_pos = index_to_pos[i]
        for j in malicious_indices:
            j_pos = index_to_pos[j]
            attacked_state = int(malicious_wrong_state_map.get(int(j), comparison_wrong_state))
            if attacked_state != comparison_wrong_state:
                phi_malicious_positive[int(i)] += float(resolvent[i_pos, j_pos]) * float(h_w_k)
            phi_malicious_negative[int(i)] += float(resolvent[i_pos, j_pos]) * float(h_w_t)

    c = -np.log(((1.0 - stub_bias) / (n_states - 1)) / stub_bias)
    stubborn_indices = groups["stubborn_indices"]
    stubborn_wrong_state_choices = np.asarray(config.get("stubborn_wrong_state_choices", []), dtype=int)
    stubborn_for_comparison = select_stubborn_indices_for_comparison(
        stubborn_indices,
        stubborn_wrong_state_choices,
        int(comparison_wrong_state),
    )
    phi_stub = compute_phi_stub(
        config["adjacency"],
        non_stubborn_indices,
        stubborn_for_comparison,
        resolvent,
        c,
    )

    phi_theoric = {
        a: phi_info[a] + phi_malicious_positive[a] - phi_malicious_negative[a] - phi_stub[a]
        for a in non_stubborn_indices
    }
    
    return {
        "phi_info": phi_info,
        "phi_malicious_positive": phi_malicious_positive,
        "phi_malicious_negative": phi_malicious_negative,
        "phi_stub": phi_stub,
        "phi_theoric": phi_theoric,
    }


def _compute_time_averaged_weights(
    adjacency_matrix: np.ndarray,
    non_stubborn_indices: np.ndarray,
) -> Dict[int, float]:
    """Compute time-averaged weights v̄ᵢ from the adjacency submatrix.
    
    For a time-invariant adjacency matrix, the time-averaged weights are given by
    the left eigenvector corresponding to eigenvalue 1 (stationary distribution).
    
    Args:
        adjacency_matrix: Full adjacency matrix
        non_stubborn_indices: Indices of non-stubborn agents
    
    Returns:
        Dict mapping agent index to v̄ᵢ
    """
    non_stubborn_indices = np.asarray(non_stubborn_indices, dtype=int)
    a_vv = adjacency_matrix[np.ix_(non_stubborn_indices, non_stubborn_indices)]
    
    # Compute left eigenvector (stationary distribution)
    # Left eigenvector corresponds to row vector: v^T @ A = v^T
    # This is equivalent to the right eigenvector of A^T
    eigenvalues, eigenvectors = np.linalg.eig(a_vv.T)
    
    # Find eigenvector with eigenvalue closest to 1
    idx = np.argmin(np.abs(eigenvalues - 1.0))
    v = np.real(eigenvectors[:, idx])
    
    # Normalize to make it a probability distribution
    v = np.abs(v) / np.sum(np.abs(v))
    
    # Create mapping
    weights = {int(agent): float(v[pos]) for pos, agent in enumerate(non_stubborn_indices)}
    return weights


def _compute_sigma_for_state(
    config: Dict,
    weights: Dict[int, float],
    h_info: float,
    h_w_k: float,
    h_w_t: float,
    comparison_wrong_state: int,
) -> float:
    """Compute weighted net drift D^{(*,k)} for the no-stubborn regime.

    D^{(*,k)} = Σᵢ∈ℐ v̄ᵢ·h_info
               + Σᵢ∈ℳ, θ^w_i = θ^k  v̄ᵢ·(0 − h_w_t)
               + Σᵢ∈ℳ, θ^w_i ≠ θ^k  v̄ᵢ·(h_w_k − h_w_t)

    For a malicious agent whose attacked state equals θ^k, h_i^{(w_i,k)} = 0
    (self-KL is zero), so only −h_w_t contributes. For agents attacking a
    different state the full (h_w_k − h_w_t) term applies.

    Args:
        config: Configuration dict with agent indices and malicious_wrong_state_choices.
        weights: Left Perron eigenvector weights v̄ᵢ (Dict[agent_idx] -> weight).
        h_info: KL(l^{θ*} ‖ l^{θ^k}) for informative agents.
        h_w_k: KL(l^{θ^w} | l^{θ^k}) for malicious agents attacking θ^w ≠ θ^k.
        h_w_t: KL(l^{θ^w} ‖ l^{θ*}) for malicious agents.
        comparison_wrong_state: The alternative state θ^k being compared against θ*.

    Returns:
        Scalar value of D^{(*,k)}.
    """
    groups = _get_agent_groups(config, {})
    informative_indices = groups["informative_indices"]
    malicious_indices = groups["malicious_indices"]

    malicious_wrong_state_choices = np.asarray(
        config.get("malicious_wrong_state_choices", []), dtype=int
    )
    malicious_wrong_state_map = {
        int(agent): int(wrong)
        for agent, wrong in zip(malicious_indices, malicious_wrong_state_choices)
    }

    # Informative contribution: Σᵢ∈ℐ v̄ᵢ·h_info
    sigma_info = 0.0
    for i in informative_indices:
        if int(i) in weights:
            sigma_info += weights[int(i)]
    sigma_info *= h_info

    # Malicious contribution: split by whether agent attacks θ^k or a different state
    sigma_mal = 0.0
    for i in malicious_indices:
        if int(i) not in weights:
            continue
        attacked_state = malicious_wrong_state_map.get(int(i), int(comparison_wrong_state))
        if int(attacked_state) == int(comparison_wrong_state):
            # h_i^{(w_i,k)} = KL(l^{theta^k} || l^{theta^k}) = 0
            sigma_mal += weights[int(i)] * (-h_w_t)
        else:
            sigma_mal += weights[int(i)] * (h_w_k - h_w_t)

    return float(sigma_info + sigma_mal)


def _compute_normalized_rates(
    history_np: np.ndarray,
    non_stubborn_indices: np.ndarray,
    true_state: int,
    wrong_state: int,
) -> np.ndarray:
    """Compute φᵢ,T/T = log(μᵢ,T(θ*) / μᵢ,T(θ^k)) / T for each non-stubborn agent.

    This is the empirical counterpart of D^{(*,k)} from Prop. (learning_outcomes):
    φᵢ,t/t → D^{(*,k)} a.s. for all agents i as t → ∞.

    Args:
        history_np: Belief history of shape (T+1, n_agents, n_states).
        non_stubborn_indices: Sorted array of non-stubborn agent indices.
        true_state: Index of the true state θ*.
        wrong_state: Index of the alternative state θ^k.

    Returns:
        Array of shape (n_non_stubborn,) with φᵢ,T/T for each agent.
    """
    eps = 1e-15
    T = history_np.shape[0] - 1
    if T <= 0:
        return np.zeros(len(non_stubborn_indices))

    final_beliefs = history_np[-1, :, :]  # shape: (n_agents, n_states)
    rates = np.zeros(len(non_stubborn_indices))
    for pos, agent_idx in enumerate(non_stubborn_indices):
        mu_true = float(np.clip(final_beliefs[agent_idx, true_state], eps, 1.0))
        mu_wrong = float(np.clip(final_beliefs[agent_idx, wrong_state], eps, 1.0))
        rates[pos] = np.log(mu_true / mu_wrong) / T
    return rates


def _classify_convergence_case(sigma: float, tolerance: float = 1e-6) -> Tuple[int, str]:
    """Classify convergence case based on Σ value.
    
    Args:
        sigma: Weighted aggregated drift
        tolerance: Threshold for determining if Σ ≈ 0
    
    Returns:
        Tuple of (case_number, description)
        - case 1: Learning (Σ > tolerance) → μᵢ(θ*) → 1
        - case 2: Mislearning (Σ < -tolerance) → μᵢ(θ*) → 0
        - case 3: Boundary (|Σ| ≤ tolerance) → uncertain behavior
    """
    if sigma > tolerance:
        return 1, "Learning: All agents converge to truth (μ(θ*) → 1)"
    elif sigma < -tolerance:
        return 2, "Mislearning: All agents converge away from truth (μ(θ*) → 0)"
    else:
        return 3, "Boundary case: Beliefs uncertain, second-order analysis needed"
