"""Benchmark section.

Renders all convergence-benchmark controls (parameter sweep configuration,
seed settings) and executes the sweep when the user presses "Run Benchmark".
Results are displayed as plots (via ``benchmark_visualization``) and an
optional raw-data table.

Usage::

    from ui.benchmark_section import render_benchmark_section

    render_benchmark_section(config, experiment_runner)
"""

import streamlit as st

from benchmark_visualization import plot_benchmark
from experiments import INTEGER_PARAMS, PARAM_RANGES


def _render_param_sweep_settings(benchmark_params):
    """Render Min / Max / Grid-points inputs for each selected parameter.

    Args:
        benchmark_params: list of parameter name strings chosen by the user.

    Returns:
        param_specs: dict mapping param name -> (lo, hi, n_points) tuple.
    """
    param_specs = {}
    if not benchmark_params:
        return param_specs

    st.markdown("**Per-parameter sweep settings**")
    for pname in benchmark_params:
        default_lo, default_hi = PARAM_RANGES[pname]
        is_int = pname in INTEGER_PARAMS

        st.markdown(f"*{pname.replace('_', ' ').title()}*")
        col_lo, col_hi, col_pts = st.columns(3)

        if is_int:
            with col_lo:
                lo_val = st.number_input("Min", key=f"bench_lo_{pname}",
                    value=int(default_lo), min_value=int(default_lo), max_value=int(default_hi), step=1)
            with col_hi:
                hi_val = st.number_input("Max", key=f"bench_hi_{pname}",
                    value=int(default_hi), min_value=int(default_lo), max_value=int(default_hi), step=1)
        else:
            with col_lo:
                lo_val = st.number_input("Min", key=f"bench_lo_{pname}",
                    value=float(default_lo), min_value=float(default_lo), max_value=float(default_hi), step=0.01)
            with col_hi:
                hi_val = st.number_input("Max", key=f"bench_hi_{pname}",
                    value=float(default_hi), min_value=float(default_lo), max_value=float(default_hi), step=0.01)

        with col_pts:
            n_pts = st.number_input("Grid points", key=f"bench_pts_{pname}",
                min_value=2, max_value=100, value=10, step=1)

        param_specs[pname] = (lo_val, hi_val, int(n_pts))

    return param_specs


def render_benchmark_section(config, experiment_runner):
    """Render the convergence benchmark UI and run the sweep on demand.

    Args:
        config: experiment config dict (must contain ``'build_kwargs'`` key).
        experiment_runner: experiment instance exposing ``run_benchmark``.
    """
    st.subheader("Convergence Benchmark")
    st.write(
        "Sweep 1 or 2 parameters over configurable ranges across multiple seeds. "
        "For each combination the simulation is re-run from scratch, keeping every "
        "other parameter fixed at the values chosen in the sidebar."
    )

    # ---- Parameter selection --------------------------------------------
    benchmark_params = st.multiselect(
        "Parameters to sweep (max 2):",
        list(PARAM_RANGES.keys()),
        max_selections=2,
    )

    benchmark_groups = st.multiselect(
        "Agent groups to display:",
        ["Normal", "Informative", "Stubborn"],
        default=["Normal", "Informative"],
    )

    # ---- Per-parameter range / grid-point controls ----------------------
    param_specs = _render_param_sweep_settings(benchmark_params)

    # ---- Seed settings --------------------------------------------------
    n_benchmark_seeds = st.number_input(
        "Number of seeds",
        min_value=1,
        max_value=200,
        value=10,
        step=1,
        help="Each grid point is evaluated this many times with different random seeds.",
    )

    benchmark_seed_start = st.number_input(
        "Starting seed for benchmark",
        min_value=0,
        value=0,
        step=1,
        help="Seeds will run from this value up to start + n_seeds - 1.",
    )

    # ---- Run ------------------------------------------------------------
    if st.button("Run Benchmark"):
        if not benchmark_params:
            st.warning("Select at least one parameter to sweep.")
            return

        total_runs = int(n_benchmark_seeds)
        for pname in benchmark_params:
            total_runs *= param_specs[pname][2]

        with st.spinner(
            f"Running benchmark: {len(benchmark_params)} parameter(s), "
            f"{n_benchmark_seeds} seed(s), ~{total_runs} total simulation(s)…"
        ):
            benchmark_df = experiment_runner.run_benchmark(
                config,
                param_names=benchmark_params,
                n_seeds=int(n_benchmark_seeds),
                param_specs=param_specs,
                seed_start=int(benchmark_seed_start),
            )

        st.success("Benchmark complete.")

        bench_fig = plot_benchmark(
            benchmark_df,
            param_names=benchmark_params,
            groups=benchmark_groups if benchmark_groups else None,
        )
        st.pyplot(bench_fig)

        with st.expander("Raw benchmark data"):
            st.dataframe(benchmark_df)
