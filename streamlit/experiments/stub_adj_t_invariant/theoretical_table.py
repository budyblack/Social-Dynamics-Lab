import numpy as np
import streamlit as st
from ..shared_utils import (
    build_threshold_table_rows,
    compute_phi_info,
    compute_phi_stub,
    compute_resolvent,
    compute_theoretical_true_state_belief,
    estimate_pair_beliefs,
    resolve_comparison_wrong_state,
    select_stubborn_indices_for_comparison,
    stubborn_belief_drift,
)


def _compute_threshold_values(
    adjacency_matrix,
    non_stubborn_indices,
    informative_indices,
    stubborn_indices_for_comparison,
    inf_bias,
    stub_bias,
    n_states,
    n_signals,
    resolvent,
):
    """Compute theoretical threshold values and phi metrics."""
    h = (1 - n_signals * inf_bias) / (n_signals - 1) * np.log((1 - inf_bias) / (inf_bias * (n_signals - 1)))
    phi_info = compute_phi_info(non_stubborn_indices, informative_indices, resolvent, h)

    c = -np.log(((1.0 - stub_bias) / (n_states - 1)) / stub_bias)
    phi_stub = compute_phi_stub(
        adjacency_matrix,
        non_stubborn_indices,
        stubborn_indices_for_comparison,
        resolvent,
        c,
    )

    threshold = {
        a: phi_info[a] / phi_stub[a] if phi_stub[a] != 0 else float("inf")
        for a in non_stubborn_indices
    }
    phi_theoric = {
        a: phi_info[a] - phi_stub[a]
        for a in non_stubborn_indices
    }

    return threshold, phi_theoric


def _render_diagnostics(history_np, stubborn_indices):
    """Render diagnostic information about stubborn agent belief drift."""
    drift = stubborn_belief_drift(history_np, stubborn_indices)
    if drift > 1e-6:
        stubborn_indices = np.asarray(stubborn_indices, dtype=int)
        st.error(
            f"❌ Error: Stubborn beliefs changed by {drift:.6f}! They should remain constant."
        )
        st.write("Stubborn initial:", history_np[0, stubborn_indices, :])
        st.write("Stubborn final:", history_np[-1, stubborn_indices, :])


def render_theoretical_threshold_table(config, params, history_np, table_height=280):
    """Render the theoretical threshold analysis table."""
    adjacency_matrix = config["adjacency"]
    informative_indices = np.asarray(config["informative_indices"], dtype=int)
    stubborn_indices = np.asarray(config["stubborn_indices"], dtype=int)
    informative_bias = params["informative_bias"]
    stub_bias = params["stubborn_bias"]
    n_states = params["n_states"]
    n_signals = params["n_signals"]
    true_state = config["true_theta"]
    wrong_state_choices = np.asarray(config.get("wrong_state_choices", []), dtype=int)

    non_stubborn_indices = np.array(
        [i for i in range(params["n_agents"]) if i not in set(stubborn_indices.tolist())],
        dtype=int,
    )

    comparison_wrong_state = resolve_comparison_wrong_state(
        config=config,
        params=params,
        true_state=true_state,
        n_states=n_states,
        wrong_state_keys=("wrong_state_choices",),
    )
    wrong_states = [s for s in range(n_states) if s != true_state]

    stubborn_indices_for_comparison = select_stubborn_indices_for_comparison(
        stubborn_indices,
        wrong_state_choices,
        comparison_wrong_state,
    )
    if len(stubborn_indices) > 0 and len(stubborn_indices_for_comparison) == 0:
        st.warning(
            f"No stubborn agents attack state {comparison_wrong_state}. "
            "Threshold denominator may be near zero for this comparison."
        )

    try:
        resolvent, spectral_radius = compute_resolvent(adjacency_matrix, non_stubborn_indices)
    except np.linalg.LinAlgError:
        a_uu = adjacency_matrix[np.ix_(non_stubborn_indices, non_stubborn_indices)]
        st.error("❌ Error: (I - A_UU) is not invertible! Check that ρ(A_UU) < 1.")
        st.write(f"Spectral radius of A_UU: {np.max(np.abs(np.linalg.eigvals(a_uu))):.6f}")
        return

    if spectral_radius >= 0.99:
        st.warning(
            f"⚠️ Warning: Spectral radius of A_UU is {spectral_radius:.6f} "
            "(should be < 1 for convergence)"
        )

    threshold_by_state = {}
    phi_theoric_by_state = {}
    for state_k in wrong_states:
        stubborn_for_state_k = select_stubborn_indices_for_comparison(
            stubborn_indices,
            wrong_state_choices,
            int(state_k),
        )
        threshold_state_k, phi_state_k = _compute_threshold_values(
            adjacency_matrix,
            non_stubborn_indices,
            informative_indices,
            stubborn_for_state_k,
            informative_bias,
            stub_bias,
            n_states,
            n_signals,
            resolvent,
        )
        threshold_by_state[int(state_k)] = threshold_state_k
        phi_theoric_by_state[int(state_k)] = phi_state_k

    mu_true_theoric = compute_theoretical_true_state_belief(
        non_stubborn_indices=non_stubborn_indices,
        wrong_states=wrong_states,
        phi_theoric_by_state=phi_theoric_by_state,
    )

    selected_state = int(comparison_wrong_state)
    threshold_values = threshold_by_state.get(selected_state, {})
    phi_theoric = phi_theoric_by_state.get(selected_state, {})

    belief_true, belief_wrong, belief_diagnostics = estimate_pair_beliefs(
        history_np,
        non_stubborn_indices,
        true_state,
        comparison_wrong_state,
        tail_fraction=0.5,
        min_tail=200,
    )
    _render_diagnostics(history_np, stubborn_indices)

    st.subheader(
        f"Theoretical Threshold: θ* (state {true_state}) vs θʷ (state {comparison_wrong_state})"
    )
    st.write(
        f"Threshold ρᵢ = Φᵢ^info / Φᵢ^stub predicts if agent converges to true state.\n"
        f"- When ρᵢ > 1, theory predicts μᵢ(θ*) > μᵢ(θʷ).\n"
        f"- When ρᵢ ≈ 1, theory predicts uncertainty (μᵢ(θ*) ≈ μᵢ(θʷ)).\n"
        f"- When ρᵢ < 1, theory predicts μᵢ(θ*) < μᵢ(θʷ)."
    )
    st.caption(
        "Empirical beliefs are estimated from late-time trajectories using oscillation-aware smoothing, not a single final iteration."
    )

    table_summary = build_threshold_table_rows(
        non_stubborn_indices=non_stubborn_indices,
        threshold_values=threshold_values,
        phi_theoric=phi_theoric,
        mu_true_theoric=mu_true_theoric,
        belief_true=belief_true,
        belief_wrong=belief_wrong,
        belief_diagnostics=belief_diagnostics,
        theory_positive_label="θ* > θʷ",
        theory_negative_label="θ* < θʷ",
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
        st.write(f"4. **Spectral radius**: ρ(A_UU) = {spectral_radius:.6f} (must be < 1)")
        st.write("5. **Multiple wrong states**: Do all stubborn agents favor the same wrong state?")
    else:
        st.success(f"✓ Good agreement! Theory matches empirics in {accuracy:.1%} of cases.")
