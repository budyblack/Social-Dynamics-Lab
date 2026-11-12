
from typing import Dict
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from ..shared_utils import (
    build_threshold_table_rows,
    compute_theoretical_true_state_belief,
    estimate_pair_beliefs,
    resolve_comparison_wrong_state,
    stubborn_belief_drift,
)
from .utils import (
    _get_agent_groups,
    _compute_resolvent_with_validation,
    _compute_theoretical_beliefs_for_state,
    _compute_time_averaged_weights,
    _compute_sigma_for_state,
    _classify_convergence_case,
    _compute_signal_terms,
)


def _render_diagnostics(history_np, stubborn_indices):
    drift = stubborn_belief_drift(history_np, stubborn_indices)
    if drift > 1e-6:
        st.error(
            f"❌ Error: Stubborn beliefs changed by {drift:.6f}! "
            "They should remain constant."
        )


def render_no_stubborn_sigma_analysis(config: Dict, params: Dict, history_np: np.ndarray):
    """Render Σ analysis for the case with no stubborn agents.
    
    This displays the weighted aggregated drift Σ for each wrong state, the predicted
    convergence case, and empirical beliefs to verify theory predictions.
    """
    groups = _get_agent_groups(config, params)
    stubborn_indices = groups["stubborn_indices"]
    non_stubborn_indices = groups["non_stubborn_indices"]
    
    # Only render if no stubborn agents
    if len(stubborn_indices) > 0:
        return
    
    n_states = int(params["n_states"])
    true_state = int(config["true_theta"])
    wrong_states = [s for s in range(n_states) if s != true_state]
    
    if not wrong_states:
        return
    
    st.subheader("Σ Analysis: No Stubborn Agents (Case 1)")
    st.write(
        "When **no stubborn agents** are present, convergence is determined by the weighted "
        "aggregated drift Σ(θ*, θᵏ). Three cases apply:\n"
        "- **Case 1 (Σ > 0)**: All agents learn the truth → μᵢ(θ*) → 1\n"
        "- **Case 2 (Σ < 0)**: Network mislearns → μᵢ(θ*) → 0\n"
        "- **Case 3 (Σ = 0)**: Boundary behavior; beliefs don't converge"
    )
    
    # Compute time-averaged weights v̄ᵢ
    try:
        weights = _compute_time_averaged_weights(config["adjacency"], non_stubborn_indices)
    except Exception as e:
        st.error(f"Failed to compute time-averaged weights: {str(e)}")
        return
    
    # Compute signal terms (h values) once - they're the same for all wrong states
    n_signals = int(params["n_signals"])
    inf_bias = float(params["informative_bias"])
    h_info, h_w_k, h_w_t = _compute_signal_terms(inf_bias, n_signals)
    
    # Compute phi values and Sigma for each wrong state
    sigma_values = {}
    case_predictions = {}
    empirical_beliefs = {}
    
    for state_k in wrong_states:
        # Compute D^{(*,k)} using Perron weights and per-agent attack targets
        sigma = _compute_sigma_for_state(
            config, weights, h_info, h_w_k, h_w_t, int(state_k)
        )
        sigma_values[state_k] = sigma
        
        # Classify case
        case_num, case_desc = _classify_convergence_case(sigma)
        case_predictions[state_k] = (case_num, case_desc)
        
        # Compute empirical beliefs
        belief_true, belief_wrong, _ = estimate_pair_beliefs(
            history_np,
            non_stubborn_indices,
            true_state,
            int(state_k),
            tail_fraction=0.8,
            min_tail=1,
        )
        empirical_beliefs[state_k] = {
            "belief_true_mean": float(np.mean(belief_true)),
            "belief_true_std": float(np.std(belief_true)),
            "belief_wrong_mean": float(np.mean(belief_wrong)),
            "belief_wrong_std": float(np.std(belief_wrong)),
        }
    
    # Display results in a structured format
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("### Theoretical Predictions")
        for state_k in wrong_states:
            sigma = sigma_values[state_k]
            case_num, case_desc = case_predictions[state_k]
            
            st.write(f"**θᵏ = {state_k} (vs θ* = {true_state})**")
            st.write(f"Σ(θ*, θᵏ) = {sigma:.6f}")
            
            if case_num == 1:
                st.success(f"✓ **Case 1**: {case_desc}")
            elif case_num == 2:
                st.error(f"✗ **Case 2**: {case_desc}")
            else:
                st.warning(f"? **Case 3**: {case_desc}")
            st.write("")
    
    with col2:
        st.write("### Empirical Beliefs (Tail Average)")
        for state_k in wrong_states:
            emp = empirical_beliefs[state_k]
            st.write(f"**θᵏ = {state_k} (vs θ* = {true_state})**")
            st.write(f"μ(θ*) = {emp['belief_true_mean']:.4f} ± {emp['belief_true_std']:.4f}")
            st.write(f"μ(θᵏ) = {emp['belief_wrong_mean']:.4f} ± {emp['belief_wrong_std']:.4f}")
            st.write("")
    
    # Display verification table
    st.write("### Theory vs Empirical Verification")
    verification_rows = []
    for state_k in wrong_states:
        sigma = sigma_values[state_k]
        case_num, case_desc = case_predictions[state_k]
        emp = empirical_beliefs[state_k]
        
        # Determine if empirical matches theory
        prediction_summary = ""
        if case_num == 1:
            # Theory predicts μ(θ*) > μ(θᵏ)
            theory_match = emp["belief_true_mean"] > emp["belief_wrong_mean"]
            prediction_summary = "μ(θ*) > μ(θᵏ)" if theory_match else "μ(θ*) ≤ μ(θᵏ)"
        elif case_num == 2:
            # Theory predicts μ(θ*) < μ(θᵏ)
            theory_match = emp["belief_true_mean"] < emp["belief_wrong_mean"]
            prediction_summary = "μ(θ*) < μ(θᵏ)" if theory_match else "μ(θ*) ≥ μ(θᵏ)"
        else:
            # Case 3: uncertain
            theory_match = True  # Any outcome is acceptable
            prediction_summary = "Uncertain (boundary case)"
        
        verification_rows.append({
            "Wrong State": state_k,
            "Σ Value": f"{sigma:.6f}",
            "Predicted Case": f"Case {case_num}",
            "Empirical": prediction_summary,
            "Match": "✓" if theory_match else "✗",
        })
    
    st.dataframe(verification_rows, use_container_width=True)
    
    # Summary visualization
    st.write("### Summary")
    all_match = all(
        (sigma_values[k] > 1e-6 and empirical_beliefs[k]["belief_true_mean"] > empirical_beliefs[k]["belief_wrong_mean"]) or
        (sigma_values[k] < -1e-6 and empirical_beliefs[k]["belief_true_mean"] < empirical_beliefs[k]["belief_wrong_mean"]) or
        (abs(sigma_values[k]) <= 1e-6)
        for k in wrong_states
    )
    
    if all_match:
        st.success("✓ All empirical results match theoretical predictions!")
    else:
        st.warning("⚠️ Some empirical results deviate from theory. Check convergence time and parameters.")


def render_theoretical_threshold_table(config, params, history_np, table_height=300):
    """Render theoretical threshold table with empirical comparison."""
    groups = _get_agent_groups(config, params)
    non_stubborn_indices = groups["non_stubborn_indices"]
    stubborn_indices = groups["stubborn_indices"]
    
    # If no stubborn agents, show Sigma analysis instead of threshold table
    if len(stubborn_indices) == 0:
        render_no_stubborn_sigma_analysis(config, params, history_np)
        return
    
    n_states = int(params["n_states"])
    true_state = int(config["true_theta"])
    wrong_states = [s for s in range(n_states) if s != true_state]
    
    # Determine comparison wrong state
    comparison_wrong_state = resolve_comparison_wrong_state(
        config=config,
        params=params,
        true_state=true_state,
        n_states=n_states,
        wrong_state_keys=("stubborn_wrong_state_choices", "malicious_wrong_state_choices"),
    )
    
    # Compute resolvent with validation
    resolvent, spectral_radius, error = _compute_resolvent_with_validation(config["adjacency"], non_stubborn_indices)
    if error or resolvent is None or spectral_radius is None:
        a_vv = config["adjacency"][np.ix_(non_stubborn_indices, non_stubborn_indices)]
        st.error(error)
        st.write(f"Spectral radius of A_VV: {np.max(np.abs(np.linalg.eigvals(a_vv))):.6f}")
        return

    if spectral_radius >= 0.99:
        st.warning(
            f"⚠️ Warning: Spectral radius of A_VV is {spectral_radius:.6f} "
            "(should be < 1 for convergence)"
        )

    # Compute theoretical beliefs for ALL wrong states (needed for multi-state scenarios)
    phi_theoric_by_state = {}
    for state_k in wrong_states:
        theoretical = _compute_theoretical_beliefs_for_state(
            config, params, int(state_k), resolvent
        )
        phi_theoric_by_state[int(state_k)] = theoretical["phi_theoric"]
    
    # Get phi data for the selected comparison state
    theoretical_selected = _compute_theoretical_beliefs_for_state(
        config, params, comparison_wrong_state, resolvent
    )
    phi_theoric = theoretical_selected["phi_theoric"]
    
    # Compute threshold values for selected state
    phi_malicious_negative = theoretical_selected["phi_malicious_negative"]
    phi_stub = theoretical_selected["phi_stub"]
    phi_info = theoretical_selected["phi_info"]
    phi_malicious_positive = theoretical_selected["phi_malicious_positive"]
    
    threshold_values = {
        a: (phi_info[a] + phi_malicious_positive[a]) / (phi_malicious_negative[a] + phi_stub[a])
        if (phi_malicious_negative[a] + phi_stub[a] != 0)
        else float("inf")
        for a in non_stubborn_indices
    }
    
    # Compute true state belief using all wrong states
    mu_true_theoric = compute_theoretical_true_state_belief(
        non_stubborn_indices=non_stubborn_indices,
        wrong_states=wrong_states,
        phi_theoric_by_state=phi_theoric_by_state,
    )
    
    # Estimate empirical beliefs
    belief_true, belief_wrong, belief_diagnostics = estimate_pair_beliefs(
        history_np,
        non_stubborn_indices,
        true_state,
        comparison_wrong_state,
        tail_fraction=0.8,
        min_tail=1,
    )
    _render_diagnostics(history_np, stubborn_indices)

    # Render explanations and table
    st.subheader(
        f"Theoretical Threshold: θ* (state {true_state}) vs θʷ (state {comparison_wrong_state})"
    )
    st.write(
        f"Threshold ρᵢ = (Φᵢ^info + Φᵢ^malicious_positive) / (Φᵢ^stub + Φᵢ^malicious_negative) predicts if agent converges to true state.\n"
        f"- When ρᵢ > 1, theory predicts μᵢ(θ*) > μᵢ(θʷ).\n"
        f"- When ρᵢ ≈ 1, theory predicts uncertainty (μᵢ(θ*) ≈ μᵢ(θʷ)).\n"
        f"- When ρᵢ < 1, theory predicts μᵢ(θ*) < μᵢ(θʷ)."
    )
    st.caption(
        "Empirical beliefs are estimated from late-time trajectories using oscillation-aware smoothing, not a single final iteration."
    )

    # Build and display table
    table_summary = build_threshold_table_rows(
        non_stubborn_indices=non_stubborn_indices,
        threshold_values=threshold_values,
        phi_theoric=phi_theoric,
        mu_true_theoric=mu_true_theoric,
        belief_true=belief_true,
        belief_wrong=belief_wrong,
        belief_diagnostics=belief_diagnostics,
        theory_positive_label="θ* > θᵏ",
        theory_negative_label="θ* < θᵏ",
    )
    st.write(f"For uncertainty margin of ρᵢ = 1±{table_summary['threshold_margin']:.2f}:")
    st.write(
        f"Mean |Δφᵢ| (theory - empirical): mean: {table_summary['mean_abs_delta_phi']:.4f} "
        f"(std: {table_summary['std_abs_delta_phi']:.4f})"
    )
    st.success(
        f"Mean |Δμᵢ(θ*)| (theory - empirical): mean: {table_summary['mean_abs_delta_mu']:.4f} "
        f"(std: {table_summary['std_abs_delta_mu']:.4f})"
    )
    st.dataframe(table_summary["table_rows"], height=table_height, width="stretch")

    matches = table_summary["matches"]
    total = table_summary["total"]
    accuracy = matches / total if total > 0 else 0
    st.metric("Theory-Empirical Agreement", f"{matches}/{total} ({accuracy:.1%})")

    if accuracy < 0.8:
        st.error("❌ Low agreement! Potential issues:")
        st.write("1. **Time-varying adjacency**: Is decay_exponent=0?")
        st.write("2. **Insufficient convergence**: Has simulation run long enough?")
        st.write("3. **Stubborn belief drift**: Are stubborn beliefs constant?")
        st.write(f"4. **Spectral radius**: ρ(A_VV) = {spectral_radius:.6f} (must be < 1)")
    else:
        st.success(f"✓ Good agreement! Theory matches empirics in {accuracy:.1%} of cases.")