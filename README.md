# Social Dynamics Lab

An interactive [Streamlit](https://streamlit.io) app for simulating and visualizing **non-Bayesian social learning** in networks of heterogeneous agents. Agents update their beliefs from their neighbours (log-linear rule) and from sparse private signals. The population can include *informative*, *stubborn* and *dis/misinformed* agents.

> **New interactive platform.** `social_dynamics_platform/` contains a Dash application with
> more models, a visual network editor, model explanations, theory-vs-simulation comparisons
> and parameter sweeps. Run it with
> `uv sync && uv run python -m social_dynamics_platform`. See
> [its README](social_dynamics_platform/README.md). The Streamlit app below is the original prototype.

## Features

- **Belief evolution:** plots how each agent's belief in the true state changes over time, plus an animated GIF of the network.
- **Agent-type graph:** shows the network topology, with nodes coloured by agent type.
- **Several experiments,** selectable from the sidebar:
  - `Log-linear (baseline)`: the baseline log-linear learning model.
  - `Heterogeneous distributions`: agents with different signal distributions.
  - `stub_adj_t_invariant`: stubborn agents with a time-invariant adjacency matrix, compared against theoretical thresholds.
  - `stub_misinf_adj_t_invariant`: stubborn and misinformed agents, compared against the theoretical predictions.
- **Topologies:** complete, cycle, line, star, random, small-world, Barabási–Albert, scale-free, star-in and star-out.
- **Convergence benchmark:** sweeps one parameter across a range and plots how convergence responds.

## Requirements

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) (recommended) or `pip`

## Quick start

With `uv`:

```bash
uv sync
uv run streamlit run streamlit/streamlit_experiment.py
```

With `pip`:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
streamlit run streamlit/streamlit_experiment.py
```

The app opens at <http://localhost:8501>. Set the parameters in the sidebar, and the simulation reruns automatically.

> Run the command from the repository root. The entry point adds the repository root to `sys.path` so it can import the `src` package.

## Project structure

```
.
├── pyproject.toml
├── src/                              # Core simulation library
│   ├── model.py                      # SparseModel: agents, states, network
│   ├── learning_rule.py              # Log-linear and DeGroot update rules
│   ├── signal_distribution.py        # Private signal distributions
│   ├── arrival_process.py            # Signal arrival processes (Bernoulli, ...)
│   ├── simulation.py                 # Simulation loop
│   ├── topology.py                   # Network topology builders
│   └── visualization.py              # Belief plots, GIFs, agent-type graph
└── streamlit/
    ├── streamlit_experiment.py       # App entry point
    ├── benchmark_visualization.py    # Parameter-sweep plots
    ├── ui/                           # Sidebar, simulation and benchmark sections
    └── experiments/                  # Experiment definitions
        ├── baseline_log_linear.py    # Shared base class for experiments
        ├── shared_utils/             # Parameter ranges, stubborn/malicious helpers
        ├── log_linear_article/
        ├── heterogenous_distributions/
        ├── stub_adj_t_invariant/
        └── stub_misinf_adj_t_invariant/
```

The app writes generated GIFs to `streamlit/generated/`, creating the folder when needed. Git ignores it.

## Adding a new experiment

1. Create a subpackage under `streamlit/experiments/` with a class that subclasses `BaselineLogLinearExperiment`, plus a `build_experiment` function.
2. Register both in `EXPERIMENT_BUILDERS` and `EXPERIMENT_CLASSES` in `streamlit/experiments/__init__.py`.

The experiment then appears in the sidebar selector.
