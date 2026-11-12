"""Shared theoretical computation utilities for theory-based experiments.

This module provides common helper functions for computing and analyzing
theoretical predictions in consensus and learning dynamics experiments.
"""

import numpy as np


def resolve_comparison_wrong_state(config, params, true_state, n_states, wrong_state_keys=()):
    wrong_states = [s for s in range(n_states) if s != true_state]
    if not wrong_states:
        return int(true_state)

    selected = params.get("comparison_wrong_state", config.get("comparison_wrong_state"))
    if selected is not None and int(selected) in wrong_states:
        return int(selected)

    all_choices = []
    for key in wrong_state_keys:
        values = np.asarray(config.get(key, []), dtype=int)
        if values.size > 0:
            all_choices.append(values)

    if all_choices:
        combined = np.concatenate(all_choices)
        unique, counts = np.unique(combined, return_counts=True)
        return int(unique[np.argmax(counts)])

    return int(wrong_states[0])


def select_stubborn_indices_for_comparison(stubborn_indices, wrong_state_choices, comparison_wrong_state):
    stubborn_indices = np.asarray(stubborn_indices, dtype=int)
    wrong_state_choices = np.asarray(wrong_state_choices, dtype=int)

    if stubborn_indices.size == 0:
        return stubborn_indices
    if wrong_state_choices.size != stubborn_indices.size:
        return stubborn_indices

    return stubborn_indices[wrong_state_choices == int(comparison_wrong_state)]


def estimate_effective_belief_pair(
    agent_belief_history,
    true_idx,
    wrong_idx,
    tail_fraction=0.8,
    min_tail=1,
):
    true_series = agent_belief_history[:, true_idx] # All time-steps beliefs for the true state
    wrong_series = agent_belief_history[:, wrong_idx]
    n_steps = len(true_series)

    if n_steps == 0:
        return 0.0, 0.0, {
            "converged": False,
            "phi_star": 0.0,
            "std": 0.0,
            "std_pair": 0.0,
            "drift": 0.0,
            "pair_drift": 0.0,
            "slope": 0.0,
            "pair_slope": 0.0,
            "tail_window": 0,
        }

    eps = 1e-15
    log_ratio_series = np.log(
        np.clip(true_series, eps, 1.0) / np.clip(wrong_series, eps, 1.0)
    )

    tail_window = int(round(float(tail_fraction) * n_steps))
    tail_window = max(int(min_tail), tail_window)
    tail_window = min(tail_window, n_steps)

    log_ratio_tail = log_ratio_series[-tail_window:]

    phi_star = float(np.mean(log_ratio_tail))
    phi_std = float(np.std(log_ratio_tail))

    pair_mass_series = np.clip(true_series, eps, 1.0) / (
        np.clip(true_series, eps, 1.0) + np.clip(wrong_series, eps, 1.0)
    )
    pair_mass_tail = pair_mass_series[-tail_window:]
    pair_std = float(np.std(pair_mass_tail))

    half = max(1, tail_window // 2)
    mean_first_half = float(np.mean(log_ratio_tail[:half]))
    mean_second_half = float(np.mean(log_ratio_tail[half:])) if tail_window > half else mean_first_half
    drift = abs(mean_second_half - mean_first_half)

    pair_mean_first_half = float(np.mean(pair_mass_tail[:half]))
    pair_mean_second_half = (
        float(np.mean(pair_mass_tail[half:])) if tail_window > half else pair_mean_first_half
    )
    pair_drift = abs(pair_mean_second_half - pair_mean_first_half)

    if tail_window > 1:
        t_axis = np.arange(tail_window, dtype=float)
        slope = float(np.polyfit(t_axis, log_ratio_tail, 1)[0])
        pair_slope = float(np.polyfit(t_axis, pair_mass_tail, 1)[0])
    else:
        slope = 0.0
        pair_slope = 0.0

    converged = (pair_drift < 0.01) and (abs(pair_slope) < 1e-5)

    eff_true = float(true_series[-tail_window:].mean())
    eff_wrong = float(wrong_series[-tail_window:].mean())

    return eff_true, eff_wrong, {
        "converged": converged,
        "phi_star": phi_star,
        "std": phi_std,
        "std_pair": pair_std,
        "drift": drift,
        "pair_drift": pair_drift,
        "slope": slope,
        "pair_slope": pair_slope,
        "tail_window": tail_window,
    }


def estimate_pair_beliefs(
    history_np,
    non_stubborn_indices,
    true_state,
    wrong_state,
    tail_fraction=0.5,
    min_tail=1,
):
    non_stubborn_indices = np.asarray(non_stubborn_indices, dtype=int)
    belief_true = np.zeros(len(non_stubborn_indices), dtype=float)
    belief_wrong = np.zeros(len(non_stubborn_indices), dtype=float)
    belief_diagnostics = []

    for idx, agent_index in enumerate(non_stubborn_indices):
        eff_true, eff_wrong, diagnostic = estimate_effective_belief_pair(
            history_np[:, agent_index, :], # All time-steps beliefs of agent_index
            true_state,
            wrong_state,
            tail_fraction=tail_fraction,
            min_tail=min_tail,
        )
        belief_true[idx] = eff_true
        belief_wrong[idx] = eff_wrong
        belief_diagnostics.append(diagnostic)

    return belief_true, belief_wrong, belief_diagnostics


def compute_resolvent(adjacency_matrix, non_stubborn_indices):
    non_stubborn_indices = np.asarray(non_stubborn_indices, dtype=int)
    submatrix = adjacency_matrix[np.ix_(non_stubborn_indices, non_stubborn_indices)]
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(submatrix))))
    resolvent = np.linalg.inv(np.eye(len(non_stubborn_indices)) - submatrix)
    return resolvent, spectral_radius


def stubborn_belief_drift(history_np, stubborn_indices):
    stubborn_indices = np.asarray(stubborn_indices, dtype=int)
    if stubborn_indices.size == 0:
        return 0.0
    return float(
        np.abs(history_np[-1, stubborn_indices, :] - history_np[0, stubborn_indices, :]).max()
    )


def compute_phi_info(non_stubborn_indices, informative_indices, resolvent, h_info):
    non_stubborn_indices = np.asarray(non_stubborn_indices, dtype=int)
    informative_indices = np.asarray(informative_indices, dtype=int)
    index_to_pos = {agent_idx: pos for pos, agent_idx in enumerate(non_stubborn_indices)}

    phi_info = {int(a): 0.0 for a in non_stubborn_indices}
    for i in non_stubborn_indices:
        i_pos = index_to_pos[int(i)]
        for j in informative_indices:
            if int(j) not in index_to_pos:
                continue
            j_pos = index_to_pos[int(j)]
            phi_info[int(i)] += float(resolvent[i_pos, j_pos]) * float(h_info)
    return phi_info


def compute_phi_stub(
    adjacency_matrix,
    non_stubborn_indices,
    stubborn_indices_for_comparison,
    resolvent,
    c_value,
):
    non_stubborn_indices = np.asarray(non_stubborn_indices, dtype=int)
    stubborn_indices_for_comparison = np.asarray(stubborn_indices_for_comparison, dtype=int)
    index_to_pos = {agent_idx: pos for pos, agent_idx in enumerate(non_stubborn_indices)}

    phi_stub = {int(a): 0.0 for a in non_stubborn_indices}
    for i in non_stubborn_indices:
        i_pos = index_to_pos[int(i)]
        for j in non_stubborn_indices:
            j_pos = index_to_pos[int(j)]
            for s in stubborn_indices_for_comparison:
                phi_stub[int(i)] += (
                    float(resolvent[i_pos, j_pos])
                    * float(adjacency_matrix[int(j), int(s)])
                    * float(c_value)
                )
    return phi_stub


def compute_theoretical_true_state_belief(non_stubborn_indices, wrong_states, phi_theoric_by_state):
    mu_true_theoric = {}
    for agent_index in np.asarray(non_stubborn_indices, dtype=int):
        phi_values = np.array(
            [phi_theoric_by_state[k][agent_index] for k in wrong_states],
            dtype=float,
        )
        exp_terms = np.exp(-phi_values)
        mu_true_theoric[int(agent_index)] = float(1.0 / (1.0 + np.sum(exp_terms)))
    return mu_true_theoric


def build_threshold_table_rows(
    non_stubborn_indices,
    threshold_values,
    phi_theoric,
    mu_true_theoric,
    belief_true,
    belief_wrong,
    belief_diagnostics,
    theory_positive_label,
    theory_negative_label,
):
    threshold_margin = 0.1
    table_rows = []
    matches = 0
    deltas_phi = []
    deltas_mu = []

    for idx, agent_index in enumerate(non_stubborn_indices):
        rho = threshold_values[agent_index]
        phi_theoric_i = phi_theoric[agent_index]
        phi_star = belief_diagnostics[idx]["phi_star"]
        delta_phi = phi_theoric_i - phi_star
        mu_theoric = float(mu_true_theoric.get(int(agent_index), np.nan))
        true = belief_true[idx]
        mu_true_diff = mu_theoric - true
        wrong = belief_wrong[idx]
        belief_diff = true - wrong

        deltas_phi.append(np.abs(delta_phi))
        deltas_mu.append(np.abs(mu_true_diff))

        if rho > 1 + threshold_margin:
            theory_prediction = theory_positive_label
        elif rho < 1 - threshold_margin:
            theory_prediction = theory_negative_label
        else:
            theory_prediction = "uncertain"

        if -threshold_margin <= phi_star <= threshold_margin:
            empirical_observation = "uncertain"
        elif phi_star > threshold_margin:
            empirical_observation = theory_positive_label
        else:
            empirical_observation = theory_negative_label

        match = theory_prediction == empirical_observation
        diagnostic = belief_diagnostics[idx]

        table_rows.append(
            {
                "agent": int(agent_index),
                "ρᵢ (threshold)": f"{rho:.4f}",
                "φᵢ* (log-ratio) theoric": f"{phi_theoric_i:+.4f}",
                "φᵢ* (log-ratio)": f"{phi_star:+.4f}",
                "Δφᵢ": f"{delta_phi:+.4f}",
                "μᵢ(θ*) theoric": f"{mu_theoric:.4f}",
                "μᵢ(θ*)": f"{true:.4f}",
                "Δμᵢ(θ*)": f"{mu_true_diff:+.4f}",
                "μᵢ(θᵏ)": f"{wrong:.4f}",
                "Δμ": f"{belief_diff:+.4f}",
                "converged?": "✓" if diagnostic["converged"] else "✗",
                "Theory": theory_prediction,
                "Empirical": empirical_observation,
                "✓ Match?": "✓" if match else "✗",
            }
        )
        if match:
            matches += 1

    total = len(non_stubborn_indices)
    return {
        "threshold_margin": threshold_margin,
        "table_rows": table_rows,
        "matches": matches,
        "total": total,
        "mean_abs_delta_phi": float(np.mean(deltas_phi)) if deltas_phi else float("nan"),
        "std_abs_delta_phi": float(np.std(deltas_phi)) if deltas_phi else float("nan"),
        "mean_abs_delta_mu": float(np.mean(deltas_mu)) if deltas_mu else float("nan"),
        "std_abs_delta_mu": float(np.std(deltas_mu)) if deltas_mu else float("nan"),
    }
