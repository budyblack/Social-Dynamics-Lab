"""Entry point for the Non-Bayesian Learning Streamlit app.

Run with::

    streamlit run streamlit/streamlit_experiment.py

The app is split into focused modules under ``ui/``:

* ``ui/sidebar.py``            - sidebar parameter widgets.
* ``ui/simulation_section.py`` - belief evolution plot, GIF, agent-type graph.
* ``ui/benchmark_section.py``  - parameter sweep / convergence benchmark.

Experiment logic lives in ``experiments/`` and ``benchmark_visualization.py``.
"""

import os
import sys

import streamlit as st

# Make the project root (parent of streamlit/) and streamlit dir importable.
# - PROJECT_ROOT for src.* packages
# - STREAMLIT_DIR for experiments, ui, and benchmark_visualization modules
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STREAMLIT_DIR = os.path.abspath(os.path.dirname(__file__))

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)
if STREAMLIT_DIR not in sys.path:
    sys.path.insert(0, STREAMLIT_DIR)

from ui.sidebar import render_sidebar
from ui.simulation_section import render_simulation_section
from ui.benchmark_section import render_benchmark_section

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Non-Bayesian Learning", page_icon="📈", layout="wide")

st.title("Non-Bayesian Learning: Heterogeneous Agents")
st.write("Set parameters in the sidebar and run the simulation to visualize belief dynamics.")

# ---------------------------------------------------------------------------
# Sidebar — all parameter widgets
# ---------------------------------------------------------------------------
experiment_runner, params = render_sidebar()

# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------
if params["informative_ratio"] + params["stubborn_ratio"] > 1.0:
    st.error("Informative ratio + stubborn ratio must be ≤ 1.0")
    st.stop()

with st.spinner("Running simulation..."):
    build_kwargs = experiment_runner.get_build_kwargs(params)
    config = experiment_runner.build_experiment(**build_kwargs)
    history_np, groups = experiment_runner.run_experiment_from_config(config)

experiment_runner.render_post_simulation(config, params, history_np)

# ---------------------------------------------------------------------------
# Section 1: Belief evolution, network visualization, final beliefs
# ---------------------------------------------------------------------------
generated_dir = os.path.join(os.path.dirname(__file__), "generated")
render_simulation_section(config, history_np, groups, generated_dir=generated_dir)

# ---------------------------------------------------------------------------
# Section 2: Convergence benchmark (parameter sweep)
# ---------------------------------------------------------------------------
st.divider()
render_benchmark_section(config, experiment_runner)
