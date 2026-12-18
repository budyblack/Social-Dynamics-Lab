# Social Dynamics Lab

An interactive platform to **learn, simulate and explore** models of opinion dynamics and non-Bayesian social learning.

How do opinions spread through a network? When does a group agree, split into clusters, or learn the truth, and when does misinformation win? Choose a model, build a network, and see what happens. The app runs locally in your browser and needs no programming.

![The Playground: scenario settings, network editor and simulation results](docs/playground.png)

## Quick start

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/budyblack/Social-Dynamics-Lab.git
cd Social-Dynamics-Lab
uv sync
uv run python -m social_dynamics_platform
```

Then open <http://127.0.0.1:8050>. The interface loads its styles and icons from the internet, so stay online.

<details>
<summary>Using pip instead of uv</summary>

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
python -m social_dynamics_platform
```

</details>

## What you can do

| Page | Purpose |
|---|---|
| **Learn** | Read the idea, equations, parameters and references of each model, with guided examples. |
| **Playground** | Build a scenario, edit the network by hand, run the simulation and play it back. Save scenarios as JSON and export trajectories as CSV. |
| **Sweep** | Vary one or two settings over many seeds and compare the outcomes as line charts or heatmaps. |

New here? Open a guided example from the home page, then change one setting at a time.

## Models

**Opinion dynamics.** Each agent holds an opinion in [0, 1] and updates it by listening to others.

| Model | Main idea |
|---|---|
| DeGroot | Agents average the opinions of their neighbours. |
| Friedkin–Johnsen | Agents also stay partly attached to their initial opinion. |
| Hegselmann–Krause | Agents average only the opinions close to their own. |
| Deffuant–Weisbuch | Pairs of agents meet, and move closer if their opinions are similar enough. |

**Non-Bayesian social learning.** Agents hold beliefs about an unknown true state. They combine their neighbours' beliefs with private signals that keep arriving.

| Model | Main idea |
|---|---|
| Linear (Jadbabaie et al., 2012) | Agents update on their own signal, then take the arithmetic mean of their neighbours' beliefs. |
| Log-linear (Molavi et al., 2018) | Agents take the geometric mean of their neighbours' beliefs, then update on their own signal. |
| Shared interpretations (Rodríguez Farrés & Cerquides, 2026) | Agents also share how they interpret the signals. |

Agents can be *regular* or *stubborn* and, in the learning models, also *informed* or *misinformed*. Networks can be generated from eleven topologies (random, small-world, scale-free, two communities and others) or drawn by hand.

## Use it from Python

The simulation engine does not depend on the interface, so it also works in scripts and notebooks:

```python
from social_dynamics_platform.core import PRESETS, simulate

result = simulate(PRESETS.get("wisdom").scenario)
result.observable   # array (time, agents): each agent's belief in the true state
```

## Repository structure

| Path | Content |
|---|---|
| [`social_dynamics_platform/`](social_dynamics_platform/) | **The platform**: simulation engine (`core/`) and web interface (`app/`). |
| `streamlit/`, `src/` | The first prototype, kept for reference only. |

The [platform README](social_dynamics_platform/README.md) covers the model details, the architecture, the limits, and how to add models, topologies and metrics.
