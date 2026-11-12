"""Sidebar UI module.

Renders all experiment parameter controls in the Streamlit sidebar and
returns a single ``params`` dict together with the resolved
``build_experiment`` callable and ``experiment_runner`` instance.

Usage::

    from ui.sidebar import render_sidebar

    build_experiment, experiment_runner, params = render_sidebar()
"""

import streamlit as st

from experiments import EXPERIMENT_BUILDERS, get_experiment_instance
from src.topology import available_topologies


def render_sidebar():
    """Render the sidebar and collect all experiment parameters.

    Returns:
        experiment_runner: experiment instance with ``build_experiment``, ``run_experiment_from_config``
            and ``run_benchmark`` methods.
        params: dict of all parameter values read from the sidebar widgets.
    """
    st.sidebar.header("Experiment Parameters")

    # ---- Experiment / topology selection --------------------------------
    experiment_name = st.sidebar.selectbox(
        "Experiment",
        options=list(EXPERIMENT_BUILDERS.keys()),
        index=0,
    )
    experiment_runner = get_experiment_instance(experiment_name)

    topology_name = st.sidebar.selectbox(
        "Topology",
        options=available_topologies(),
        index=0,
    )

    # ---- General simulation parameters ----------------------------------
    n_agents = st.sidebar.slider("Number of agents", min_value=5, max_value=1000, value=22, step=1)
    n_states = st.sidebar.slider("Number of states", min_value=2, max_value=6, value=2, step=1)
    n_signals = st.sidebar.slider("Number of signals", min_value=2, max_value=6, value=2, step=1)
    steps = st.sidebar.slider("Simulation steps", min_value=10, max_value=10000, value=1000, step=10)

    st.sidebar.markdown("---")

    # ---- Agent-type ratios ----------------------------------------------
    informative_ratio = st.sidebar.slider(
        "Informative ratio", min_value=0.0, max_value=1.0, value=0.05, step=0.01
    )
    stubborn_ratio = st.sidebar.slider(
        "Stubborn ratio", min_value=0.0, max_value=1.0, value=0.05, step=0.01
    )

    st.sidebar.markdown("---")

    # ---- Adjacency parameters -------------------------------------------
    adjacency_mean = st.sidebar.slider(
        "Adjacency mean", min_value=0.01, max_value=1.0, value=0.5, step=0.01
    )
    adjacency_std = st.sidebar.slider(
        "Adjacency std", min_value=0.0, max_value=1.0, value=0.2, step=0.01
    )
    decay_exponent = st.sidebar.slider(
        "Adjacency decay exponent (0 = fixed)", min_value=0.0, max_value=2.0, value=0.8, step=0.01
    )

    st.sidebar.markdown("---")

    # ---- Bias parameters ------------------------------------------------
    informative_bias = st.sidebar.slider(
        "Informative bias", min_value=0.0, max_value=1.0, value=0.2, step=0.01
    )
    stubborn_bias = st.sidebar.slider(
        "Stubborn bias", min_value=0.0, max_value=1.0, value=0.8, step=0.01
    )

    st.sidebar.markdown("---")

    # ---- Arrival probabilities ------------------------------------------
    normal_arrival_prob = st.sidebar.slider(
        "Normal arrival probability", min_value=0.0, max_value=1.0, value=1.0, step=0.01
    )
    informative_arrival_prob = st.sidebar.slider(
        "Informative arrival probability", min_value=0.0, max_value=1.0, value=1.0, step=0.01
    )
    stubborn_arrival_prob = st.sidebar.slider(
        "Stubborn arrival probability", min_value=0.0, max_value=1.0, value=0.0, step=0.01
    )

    # ---- Random seed ----------------------------------------------------
    seed_input = st.sidebar.number_input(
        "Random seed (-1 for random)", min_value=-1, value=1, step=1
    )
    random_seed = None if seed_input < 0 else int(seed_input)

    params = dict(
        experiment_name=experiment_name,
        topology_name=topology_name,
        n_agents=n_agents,
        n_states=n_states,
        n_signals=n_signals,
        steps=steps,
        informative_ratio=informative_ratio,
        stubborn_ratio=stubborn_ratio,
        adjacency_mean=adjacency_mean,
        adjacency_std=adjacency_std,
        decay_exponent=decay_exponent,
        informative_bias=informative_bias,
        stubborn_bias=stubborn_bias,
        normal_arrival_prob=normal_arrival_prob,
        informative_arrival_prob=informative_arrival_prob,
        stubborn_arrival_prob=stubborn_arrival_prob,
        random_seed=random_seed,
    )

    extra_params = experiment_runner.render_sidebar_options(params)
    if extra_params is None:
        extra_params = {}

    params.update(extra_params)

    return experiment_runner, params
