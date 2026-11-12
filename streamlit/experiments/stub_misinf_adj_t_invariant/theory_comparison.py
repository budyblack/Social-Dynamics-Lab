import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from ..shared_utils import (
    compute_theoretical_true_state_belief,
    estimate_pair_beliefs,
    resolve_comparison_wrong_state,
)
from .utils import (
    _get_agent_groups,
    _compute_resolvent_with_validation,
    _compute_theoretical_beliefs_for_state,
    _compute_time_averaged_weights,
    _compute_sigma_for_state,
    _compute_signal_terms,
    _compute_normalized_rates,
)
from typing import Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    from .stub_misinf_adj_t_invariant import StubMisinfAdjTimeInvariant


def _plot_theory_comparison_results(
    group_agent_errors: Dict[str, np.ndarray],
    group_seed_mae: Dict[str, np.ndarray],
) -> plt.Figure:
    """Plot per-agent and seed-averaged belief errors by agent type (Case 2)."""
    GROUP_ORDER = ["Informative", "Normal", "Malicious"]
    GROUP_COLORS = {"Informative": "#1f77b4", "Normal": "#ff7f0e", "Malicious": "#2ca02c"}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    labels = [g for g in GROUP_ORDER if group_agent_errors[g].size > 0]
    if not labels:
        raise ValueError("No informative/normal/malicious agents available for plotting.")

    # Left panel: per-agent error distribution across all seeds
    data_all = [group_agent_errors[g].flatten() for g in labels]
    colors = [GROUP_COLORS[g] for g in labels]
    box = axes[0].boxplot(data_all, tick_labels=labels, patch_artist=True)
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
    axes[0].set_title("Per-agent |μ_theory − μ_empirical|")
    axes[0].set_ylabel("Absolute error")
    axes[0].set_ylim([0, 1])
    axes[0].grid(axis="y", alpha=0.25)

    # Right panel: seed-averaged MAE with 95% CI
    x = np.arange(len(labels))
    means, cis = [], []
    for g in labels:
        vals = group_seed_mae[g].flatten()
        means.append(float(np.mean(vals)))
        cis.append(np.percentile(vals, [2.5, 97.5]))

    means = np.array(means)
    cis = np.array(cis)
    lower_err = (means - cis[:, 0]).flatten()
    upper_err = (cis[:, 1] - means).flatten()

    axes[1].errorbar(
        x, means, yerr=[lower_err, upper_err],
        fmt="o", color="black", ecolor="black",
        linewidth=2, markersize=8, capsize=5, alpha=0.8,
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_title("Seed-averaged MAE (95% CI)")
    axes[1].set_ylabel("Mean absolute error")
    axes[1].set_ylim([0, 1])
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("Theory vs Simulation: true-state belief error by agent type")
    return fig


def _plot_case1_comparison_results(
    sigma_by_state: Dict[int, float],
    group_agent_rates: Dict[str, np.ndarray],
    comparison_wrong_state: int,
    T_sim: int,
) -> plt.Figure:
    """Plot rate-based theory check for Case 1 (no stubborn agents).

    Single panel: distribution of φᵢ,T/T per agent group across all seeds, with
    D^{(*,k)} drawn as the theoretical reference.  Belief synchronization
    (Lemma synchronization) guarantees all groups share the same asymptotic rate,
    so all boxes should cluster near D^{(*,k)}.
    """
    GROUP_ORDER = ["Informative", "Normal", "Malicious"]
    GROUP_COLORS = {"Informative": "#1f77b4", "Normal": "#ff7f0e", "Malicious": "#2ca02c"}

    labels = [g for g in GROUP_ORDER if group_agent_rates[g].size > 0]
    if not labels:
        raise ValueError("No agents available for plotting.")

    D_k = sigma_by_state[comparison_wrong_state]

    fig, ax = plt.subplots(1, 1, figsize=(6, 4.5), constrained_layout=True)

    data_all = [group_agent_rates[g].flatten() for g in labels]
    colors = [GROUP_COLORS[g] for g in labels]
    box = ax.boxplot(data_all, tick_labels=labels, patch_artist=True)
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
    ax.axhline(
        D_k, color="red", linestyle="--", linewidth=1.5, alpha=0.9,
        label=f"D^(*,{comparison_wrong_state}) = {D_k:+.6f}",
    )
    ax.axhline(0, color="gray", linestyle=":", linewidth=1.0, alpha=0.4)
    ax.set_title(
        f"Empirical normalized drift  φᵢ,T/T  by group  (T = {T_sim})\n"
        f"Theory: all groups → D^(*,{comparison_wrong_state}) (synchronization)"
    )
    ax.set_ylabel("φᵢ,T / T")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="best", fontsize=8)

    sigma_str = ", ".join(f"D^(*,{k})={v:+.6f}" for k, v in sorted(sigma_by_state.items()))
    fig.suptitle(
        f"Case 1 — Rate Convergence: φᵢ,T/T → D^(*,k)  (T = {T_sim})\n{sigma_str}"
    )
    return fig


def _render_case1_extra_stats(
    sigma_by_state: Dict[int, float],
    max_belief_diffs_per_seed: List[float],
    convergence_pcts_per_state: Dict[int, List[float]],
    tolerance: float = 1e-6,
) -> None:
    """Display synchronization and convergence-direction statistics as Streamlit widgets.

    Synchronization (Lemma synchronization):
        max_{i,j ∈ V} |μᵢ,T(θ*) − μⱼ,T(θ*)| across seeds — should stay bounded.

    Convergence direction (Prop. learning_outcomes):
        For each wrong state k, % of agents whose φᵢ,T^{(*,k)} has the sign
        predicted by D^{(*,k)}.  Should approach 100 % as T → ∞.
    """
    import pandas as pd

    # ── Belief synchronization ────────────────────────────────────────────────
    st.markdown("#### Belief synchronization  (Lemma synchronization)")
    st.caption(
        "max_{i,j} |μ̄ᵢ(θ*) − μ̄ⱼ(θ*)| per seed, where μ̄ is the mean belief "
        "over the last 10 time steps.  "
        "Theory guarantees this is uniformly bounded by Δ₀ + 2MK < ∞."
    )
    if max_belief_diffs_per_seed:
        diffs = np.array(max_belief_diffs_per_seed)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean", f"{float(np.mean(diffs)):.4f}")
        c2.metric("Std", f"{float(np.std(diffs)):.4f}")
        c3.metric("Min", f"{float(np.min(diffs)):.4f}")
        c4.metric("Max", f"{float(np.max(diffs)):.4f}")

    # ── Convergence direction ─────────────────────────────────────────────────
    st.markdown("#### Convergence direction  (Prop. learning_outcomes)")
    st.caption(
        "% agents with φᵢ,T^{(*,k)} in the direction predicted by D^{(*,k)} "
        "(D>0 → φ>0 truth learning; D<0 → φ<0 misinformation dominance).  "
        "Should → 100 % as T → ∞."
    )

    rows = []
    for k in sorted(convergence_pcts_per_state.keys()):
        D_val = sigma_by_state.get(k, 0.0)
        if abs(D_val) <= tolerance:
            continue
        pcts = np.array(convergence_pcts_per_state[k])
        if len(pcts) == 0:
            continue
        ci = np.percentile(pcts, [2.5, 97.5])
        rows.append({
            "State k": k,
            "D^{(*,k)}": f"{D_val:+.6f}",
            "Direction": "truth  (μ(θ*)→1)" if D_val > 0 else "misinfo  (μ(θ*)→0)",
            "Mean %": f"{float(np.mean(pcts)):.1f}",
            "Std %": f"{float(np.std(pcts)):.1f}",
            "95% CI": f"[{ci[0]:.1f}, {ci[1]:.1f}]",
            "Min %": f"{float(np.min(pcts)):.1f}",
            "Max %": f"{float(np.max(pcts)):.1f}",
        })

    if rows:
        st.dataframe(pd.DataFrame(rows).set_index("State k"), use_container_width=True)
    else:
        st.info("No non-knife-edge wrong states to report.")


def render_theory_comparison(
    config: Dict,
    params: Dict,
    experiment_instance: "StubMisinfAdjTimeInvariant",
):
    """Render theory vs simulation comparison UI for multiple seeds.

    Handles both regimes correctly:

    - Case 1 (no stubborn agents, S = ∅):
        A_VV is row-stochastic (ρ = 1), so the resolvent (I − A_VV)⁻¹ does not
        exist and the fixed-point formula does not apply.  Theory (Prop.
        learning_outcomes) predicts the QUANTITATIVE asymptotic rate:
            φᵢ,t / t  →  D^{(*,k)}  a.s.  for every agent i.
        Belief synchronization (Lemma synchronization) further guarantees that
        all agents share the same rate regardless of group.  The empirical test
        is therefore metric: does φᵢ,T/T ≈ D^{(*,k)} at the final timestep T?
        The comparison is |φᵢ,T/T − D^{(*,k)}|, which should shrink as T grows.

    - Case 2 (stubborn agents present, S ≠ ∅):
        ρ(A_VV) < 1, the resolvent exists, and expected beliefs converge to the
        agent-specific fixed point φ_i* = (I − A_VV)⁻¹(ξ̄ + b) (Prop. fixed_point).
        Theoretical μ(θ*) is agent-specific; the comparison is metric:
        |μ_theory − μ_empirical|.
    """
    st.subheader("Theory vs Simulation Comparison (Multiple Seeds)")
    st.write(
        "Run the same experiment with multiple seeds to compare "
        "theoretical and empirical beliefs."
    )

    col1, col2 = st.columns(2)
    with col1:
        n_comparison_seeds = st.number_input(
            "Number of seeds", min_value=1, max_value=10000, value=5, step=1
        )
    with col2:
        comparison_seed_start = st.number_input(
            "Starting seed", min_value=0, value=0, step=1
        )

    if not st.button("Run Theory Comparison", key="theory_comparison_button"):
        return

    GROUP_ORDER = ["Informative", "Normal", "Malicious"]
    config_copy = config.copy()

    # ── Agent structure (fixed across seeds) ──────────────────────────────────
    groups = _get_agent_groups(config_copy, params)
    non_stubborn_indices = groups["non_stubborn_indices"]
    stubborn_indices = groups["stubborn_indices"]
    informative_indices = groups["informative_indices"]
    malicious_indices = groups["malicious_indices"]

    true_state = int(config_copy["true_theta"])
    n_states = int(params["n_states"])
    wrong_states = [s for s in range(n_states) if s != true_state]

    if not wrong_states:
        st.error("Need at least 2 states for theory comparison.")
        return

    # ── Group index maps (same for both cases) ────────────────────────────────
    informative_ns = np.intersect1d(informative_indices, non_stubborn_indices)
    malicious_ns = np.intersect1d(malicious_indices, non_stubborn_indices)
    normal_ns = np.setdiff1d(
        non_stubborn_indices, np.union1d(informative_ns, malicious_ns)
    )
    group_indices: Dict[str, np.ndarray] = {
        "Informative": informative_ns,
        "Normal": normal_ns,
        "Malicious": malicious_ns,
    }

    # comparison_wrong_state is used to select which pair (θ*, θᵏ) to analyse.
    comparison_wrong_state = resolve_comparison_wrong_state(
        config=config_copy,
        params=params,
        true_state=true_state,
        n_states=n_states,
        wrong_state_keys=("stubborn_wrong_state_choices", "malicious_wrong_state_choices"),
    )

    has_stubborn = len(stubborn_indices) > 0
    progress_bar = st.progress(0)
    status_text = st.empty()
    successful_seeds = 0

    # ══════════════════════════════════════════════════════════════════════════
    # Case 2: stubborn agents present — metric comparison |μ_theory − μ_emp|
    # ══════════════════════════════════════════════════════════════════════════
    if has_stubborn:
        resolvent, spectral_radius, error = _compute_resolvent_with_validation(
            config_copy["adjacency"], non_stubborn_indices
        )
        if error:
            st.error(f"Failed to compute resolvent: {error}")
            return

        phi_theoric_by_state: Dict[int, Dict] = {}
        for state_k in wrong_states:
            theoretical = _compute_theoretical_beliefs_for_state(
                config_copy, params, int(state_k), resolvent
            )
            phi_theoric_by_state[int(state_k)] = theoretical["phi_theoric"]

        mu_true_theoric: Dict[int, float] = compute_theoretical_true_state_belief(
            non_stubborn_indices=non_stubborn_indices,
            wrong_states=wrong_states,
            phi_theoric_by_state=phi_theoric_by_state,
        )
        st.info(
            f"Case 2 — stubborn agents present. "
            f"ρ(A_VV) = {spectral_radius:.6f}. "
            f"Theoretical prediction: agent-specific fixed point "
            f"φ* = (I − A_VV)⁻¹(ξ̄ + b)."
        )

        aggregated_errors: Dict[str, list] = {g: [] for g in GROUP_ORDER}
        aggregated_mae: Dict[str, list] = {g: [] for g in GROUP_ORDER}

        for i, seed in enumerate(
            range(int(comparison_seed_start), int(comparison_seed_start) + int(n_comparison_seeds))
        ):
            status_text.text(f"Running seed {i + 1}/{n_comparison_seeds}...")
            progress_bar.progress((i + 1) / int(n_comparison_seeds))
            try:
                config_copy["random_seed"] = int(seed)
                history_np, _ = experiment_instance.run_experiment_from_config(config_copy)

                # belief_true[pos] = tail-averaged μ_i(θ*) for agent at position pos
                # in non_stubborn_indices.
                belief_true, _, _ = estimate_pair_beliefs(
                    history_np,
                    non_stubborn_indices,
                    true_state,
                    comparison_wrong_state,
                    tail_fraction=0.8,
                    min_tail=1,
                )

                for group_name, grp_idx in group_indices.items():
                    if len(grp_idx) == 0:
                        continue
                    positions = np.searchsorted(non_stubborn_indices, grp_idx)
                    empirical_vals = belief_true[positions]
                    theoretical_vals = np.array(
                        [mu_true_theoric[int(idx)] for idx in grp_idx]
                    )
                    errors = np.abs(empirical_vals - theoretical_vals)
                    aggregated_errors[group_name].append(errors.tolist())
                    aggregated_mae[group_name].append(float(np.mean(errors)))

                successful_seeds += 1
            except Exception as e:
                st.warning(f"Seed {seed} failed: {str(e)}")

        if successful_seeds == 0:
            st.error("All seeds failed! Check parameters and seed settings.")
            return

        errors_np = {g: np.array(aggregated_errors[g]) for g in GROUP_ORDER}
        mae_np = {g: np.array(aggregated_mae[g]) for g in GROUP_ORDER}

        st.success(f"✓ Completed {successful_seeds} seed(s)")

        if not any(errors_np[g].size > 0 for g in GROUP_ORDER):
            st.error("No agents found in any seed. Check if agents are being created.")
            return

        fig = _plot_theory_comparison_results(errors_np, mae_np)
        st.pyplot(fig)

    # ══════════════════════════════════════════════════════════════════════════
    # Case 1: no stubborn agents — quantitative rate comparison
    #
    # Theory (Prop. learning_outcomes) predicts:
    #   φᵢ,t / t  →  D^{(*,k)}  a.s.  for EVERY agent i  (same rate).
    # Belief synchronization (Lemma synchronization) guarantees |φᵢ,t − φⱼ,t| ≤ C,
    # so all agents share the same asymptotic normalized rate.
    #
    # Empirical test: at the final simulation step T, compute
    #   φᵢ,T / T = log(μᵢ,T(θ*) / μᵢ,T(θ^k)) / T
    # and measure the absolute error |φᵢ,T/T − D^{(*,k)}| per agent group.
    # This mirrors the metric comparison done for Case 2.
    # ══════════════════════════════════════════════════════════════════════════
    else:
        n_signals = int(params["n_signals"])
        inf_bias = float(params["informative_bias"])

        try:
            weights = _compute_time_averaged_weights(
                config_copy["adjacency"], non_stubborn_indices
            )
        except Exception as e:
            st.error(f"Failed to compute left Perron eigenvector: {e}")
            return

        h_info, h_w_k, h_w_t = _compute_signal_terms(inf_bias, n_signals)

        sigma_by_state: Dict[int, float] = {
            int(state_k): _compute_sigma_for_state(
                config_copy, weights, h_info, h_w_k, h_w_t, int(state_k)
            )
            for state_k in wrong_states
        }

        D_k = sigma_by_state[comparison_wrong_state]
        drift_summary = ", ".join(
            f"D^(*,{k}) = {v:+.6f}" for k, v in sorted(sigma_by_state.items())
        )
        st.info(
            f"Case 1 — no stubborn agents. {drift_summary}. "
            f"Theory (Prop. learning_outcomes) predicts φᵢ,T/T → {D_k:+.6f} "
            f"for all agents (belief synchronization guarantees a common rate)."
        )

        tolerance = 1e-6
        if abs(D_k) <= tolerance:
            st.warning(
                f"Boundary case: D^(*,{comparison_wrong_state}) ≈ 0. "
                "The log-belief ratio grows sub-linearly; the rate φᵢ,T/T → 0 "
                "but the comparison |φᵢ,T/T − D^{(*,k)}| is not informative at "
                "finite T. Increase the number of time steps or adjust parameters."
            )
            return

        aggregated_rates: Dict[str, list] = {g: [] for g in GROUP_ORDER}
        max_belief_diffs: List[float] = []
        convergence_pcts: Dict[int, List[float]] = {int(k): [] for k in wrong_states}
        T_sim: int = 0
        _eps = 1e-15

        for i, seed in enumerate(
            range(int(comparison_seed_start), int(comparison_seed_start) + int(n_comparison_seeds))
        ):
            status_text.text(f"Running seed {i + 1}/{n_comparison_seeds}...")
            progress_bar.progress((i + 1) / int(n_comparison_seeds))
            try:
                config_copy["random_seed"] = int(seed)
                history_np, _ = experiment_instance.run_experiment_from_config(config_copy)

                T_sim = history_np.shape[0] - 1

                # φᵢ,T/T for every non-stubborn agent (shape: n_non_stubborn)
                rates = _compute_normalized_rates(
                    history_np, non_stubborn_indices, true_state, comparison_wrong_state
                )
                for group_name, grp_idx in group_indices.items():
                    if len(grp_idx) == 0:
                        continue
                    # non_stubborn_indices is sorted; np.searchsorted is valid.
                    positions = np.searchsorted(non_stubborn_indices, grp_idx)
                    aggregated_rates[group_name].append(rates[positions].tolist())

                # Belief synchronization: max_{i,j} |μᵢ(θ*) − μⱼ(θ*)|
                # Use the mean over the last 10 steps to reduce sampling noise.
                final_beliefs = history_np[-1, :, :]  # (n_agents, n_states)
                tail_beliefs = history_np[-10:, :, :]  # (≤10, n_agents, n_states)
                mu_star_ns = tail_beliefs[:, non_stubborn_indices, true_state].mean(axis=0)
                max_belief_diffs.append(float(np.max(mu_star_ns) - np.min(mu_star_ns)))

                # Convergence direction: per wrong state k, % agents whose
                # log-belief ratio φᵢ,T^{(*,k)} has the sign predicted by D^{(*,k)}.
                for k in wrong_states:
                    D_val = sigma_by_state[int(k)]
                    if abs(D_val) <= tolerance:
                        continue  # skip knife-edge states
                    mu_star = np.clip(final_beliefs[non_stubborn_indices, true_state], _eps, 1.0)
                    mu_k = np.clip(final_beliefs[non_stubborn_indices, int(k)], _eps, 1.0)
                    phi_T_k = np.log(mu_star / mu_k)
                    if D_val > 0:
                        pct = float(np.mean(phi_T_k > 0) * 100)
                    else:
                        pct = float(np.mean(phi_T_k < 0) * 100)
                    convergence_pcts[int(k)].append(pct)

                successful_seeds += 1
            except Exception as e:
                st.warning(f"Seed {seed} failed: {str(e)}")

        if successful_seeds == 0:
            st.error("All seeds failed! Check parameters and seed settings.")
            return

        rates_np = {g: np.array(aggregated_rates[g]) for g in GROUP_ORDER}

        st.success(f"✓ Completed {successful_seeds} seed(s)")
        if T_sim > 0:
            st.caption(
                f"φᵢ,T/T is evaluated at T = {T_sim}. "
                "The approximation error shrinks as T increases "
                "(convergence is O(1/√T) in the knife-edge case and faster otherwise)."
            )

        if not any(rates_np[g].size > 0 for g in GROUP_ORDER):
            st.error("No agents found in any seed. Check if agents are being created.")
            return

        fig = _plot_case1_comparison_results(
            sigma_by_state, rates_np, comparison_wrong_state, T_sim,
        )
        st.pyplot(fig)
        _render_case1_extra_stats(sigma_by_state, max_belief_diffs, convergence_pcts, tolerance)
