import itertools

import numpy as np
import pandas as pd

from src.arrival_process import BernoulliArrival
from src.learning_rule import LogLinearRule
from src.model import SparseModel
from src.signal_distribution import SignalDistribution
from src.simulation import Simulation
from src.topology import build_topology_matrix

from .shared_utils import INTEGER_PARAMS, PARAM_RANGES

CONVERGENCE_THRESHOLD = 0.9


class BaselineLogLinearExperiment:
    """Baseline log-linear experiment with overridable building blocks.

    Subclasses can override any method to modify only the parts of the
    experiment pipeline that differ (likelihoods, adjacency, beliefs, etc.).
    """

    name = "streamlit_log_linear_foundations_time_varying"
    time_varying_adjacency = True

    def render_sidebar_options(self, params=None):
        """Render experiment-specific sidebar widgets.

        Returns:
            dict with additional params to merge into the shared sidebar params.
        """

        return {}

    def get_extra_build_kwargs(self, params):
        """Return experiment-specific kwargs for ``build_experiment`` from sidebar params."""

        return {}

    def get_build_kwargs(self, params):
        """Build common ``build_experiment`` kwargs from shared sidebar params."""

        build_kwargs = dict(
            n_agents=params["n_agents"],
            n_states=params["n_states"],
            n_signals=params["n_signals"],
            true_theta=0,
            steps=params["steps"],
            informative_ratio=params["informative_ratio"],
            stubborn_ratio=params["stubborn_ratio"],
            adjacency_mean=params["adjacency_mean"],
            adjacency_std=params["adjacency_std"],
            decay_exponent=params["decay_exponent"],
            informative_bias=params["informative_bias"],
            stubborn_bias=params["stubborn_bias"],
            normal_arrival_prob=params["normal_arrival_prob"],
            informative_arrival_prob=params["informative_arrival_prob"],
            stubborn_arrival_prob=params["stubborn_arrival_prob"],
            random_seed=params["random_seed"],
            topology_name=params["topology_name"],
        )
        build_kwargs.update(self.get_extra_build_kwargs(params))
        return build_kwargs

    def render_post_simulation(self, config, params, history_np):
        """Render experiment-specific content after the simulation run."""

        return None

    def _compute_partition_counts(self, n_agents, informative_ratio=1.0, stubborn_ratio=0.0):
        n_informative = int(round(n_agents * informative_ratio))
        n_stubborn = int(round(n_agents * stubborn_ratio))
        n_informative = int(np.clip(n_informative, 0, n_agents))
        n_stubborn = int(np.clip(n_stubborn, 0, n_agents))

        if n_informative + n_stubborn > n_agents:
            raise ValueError(
                "Informative and stubborn agents exceed total agents: "
                f"{n_informative} + {n_stubborn} > {n_agents}"
            )

        return n_informative, n_stubborn

    def _validate_topology_matrix(self, topology_matrix, n_agents):
        matrix = np.asarray(topology_matrix, dtype=float)
        if matrix.shape != (n_agents, n_agents):
            raise ValueError(
                "topology_matrix must be square with shape "
                f"({n_agents}, {n_agents}), got {matrix.shape}."
            )
        if np.any(matrix < 0):
            raise ValueError("topology_matrix must be non-negative.")
        if np.any(matrix.sum(axis=1) <= 0):
            bad_rows = np.where(matrix.sum(axis=1) <= 0)[0]
            raise ValueError(
                "Each agent must have at least one allowed incoming edge in topology. "
                f"Invalid rows: {bad_rows.tolist()}."
            )
        return matrix

    def compute_agent_partitions(
        self,
        n_agents,
        informative_ratio=1.0,
        stubborn_ratio=0.0,
    ):
        """Split agents into informative, stubborn, and normal contiguous ranges."""

        n_informative, n_stubborn = self._compute_partition_counts(
            n_agents,
            informative_ratio,
            stubborn_ratio,
        )

        informative_indices = np.arange(n_informative)
        stubborn_indices = np.arange(n_agents - n_stubborn, n_agents)
        normal_indices = np.arange(n_informative, n_agents - n_stubborn)

        return informative_indices, stubborn_indices, normal_indices

    def _normalize_probabilities(self, row, min_prob=1e-8):
        """Make sure the matrix is row-stochastic."""

        row = np.maximum(row, min_prob)
        return row / row.sum()

    def generate_likelihoods(
        self,
        n_agents,
        n_states,
        n_signals,
        true_state,
        informative_indices,
        rng,
        bias=0.75,
    ):
        """Build state-conditioned likelihoods with anchored informative signals.

        Non-informative agents use uniform likelihoods. Informative agents get a
        signal with value `bias` for the true state, while remaining (1-bias) is spread
        across other signals and normalized after tiny noise to avoid ties.
        """

        if n_signals < n_states:
            raise ValueError(
                "The log-linear setup requires at least one distinct anchor signal per state: "
                f"n_signals ({n_signals}) must be >= n_states ({n_states})."
            )

        if not (0.0 < bias < 1.0):
            raise ValueError("bias must be in (0, 1) for strictly informative full-support likelihoods.")

        informative_set = set(np.asarray(informative_indices, dtype=int).tolist())

        likelihoods = np.zeros((n_agents, n_states, n_signals), dtype=float)
        baseline = np.ones(n_signals, dtype=float) / n_signals
        likelihoods[:, :, :] = baseline

        for i in range(n_agents):
            if i not in informative_set:
                continue

            for theta in range(n_states):
                row = np.full(n_signals, (1.0 - bias) / (n_signals - 1), dtype=float)
                anchor_signal = theta
                row[anchor_signal] = bias
                #row += rng.uniform(0.0, 1e-6, size=n_signals)
                likelihoods[i, theta, :] = self._normalize_probabilities(row)

        return likelihoods

    def normal_distribution_sample(self, mean, std, rng, size=1):
        """Draw normal samples from the provided RNG (small helper for adjacency)."""

        return rng.normal(loc=mean, scale=std, size=size)

    def build_positive_base_adjacency(
        self,
        n,
        rng,
        topology_matrix,
        adjacency_mean=0.5,
        adjacency_std=0.2,
        stubborn_indices=(),
    ):
        """Create a row-stochastic positive adjacency matrix.

        Non-stubborn rows are sampled from a clipped normal distribution only on
        edges allowed by topology_matrix, then normalized. Stubborn rows are
        forced to identity behavior.
        """

        adjacency = np.zeros((n, n), dtype=float)
        stubborn_indices = np.asarray(stubborn_indices, dtype=int)

        non_stubborn_agents = np.arange(n)
        if stubborn_indices.size > 0:
            non_stubborn_agents = np.delete(non_stubborn_agents, stubborn_indices)

        for i in non_stubborn_agents:
            adjacency_row = self.normal_distribution_sample(adjacency_mean, adjacency_std, rng=rng, size=n)
            adjacency_row = np.clip(adjacency_row, 1e-8, None)
            adjacency_row = adjacency_row * topology_matrix[i, :]
            row_sum = adjacency_row.sum()
            if row_sum <= 0:
                raise ValueError(
                    "Topology has no allowed incoming neighbors for non-stubborn agent "
                    f"{int(i)}. Enable self-loops or adjust topology."
                )
            adjacency[i, :] = adjacency_row / row_sum

        if stubborn_indices.size > 0:
            invalid_stubborn = stubborn_indices[topology_matrix[stubborn_indices, stubborn_indices] <= 0]
            if invalid_stubborn.size > 0:
                raise ValueError(
                    "Stubborn agents require self-loops in topology. "
                    f"Missing self-loops for indices: {invalid_stubborn.tolist()}."
                )
            adjacency[stubborn_indices, :] = 0
            adjacency[stubborn_indices, stubborn_indices] = 1
        
        return adjacency

    def build_time_varying_adjacency(
        self,
        base_adjacency,
        topology_matrix,
        steps,
        decay_exponent=0.8,
        decay_scale=1.0,
        min_mixing=1e-6,
        stubborn_indices=(),
    ):
        """Construct a time-indexed adjacency schedule by gradually reducing social mixing.

          Logic by step:
          1) Start from a fixed `base_adjacency` (long-run social influence pattern).
          2) For each time `t`, compute a mixing weight
              `lam_t = decay_scale / (t + 1)^decay_exponent`.
          3) Clip `lam_t` into `[min_mixing, 1]` so mixing never vanishes completely
              (unless you intentionally set `min_mixing=0`) and never exceeds 1.
          4) Interpolate between self-reliance and social influence:
              `A_t = (1 - lam_t) * I + lam_t * base_adjacency`,
              where `I` is the identity matrix.
          5) Row-normalize `A_t` to keep each row stochastic.

          Interpretation:
          - Early steps (larger `lam_t`): agents weigh neighbors more.
          - Later steps (smaller `lam_t`): dynamics move closer to identity, meaning
             more persistence of each agent's own interim belief.
          - If `decay_exponent == 0`, the schedule is constant and equal to
             `base_adjacency` at every step.
        """

        if steps <= 0:
            raise ValueError("steps must be positive.")
        if decay_exponent < 0:
            raise ValueError("decay_exponent must be non-negative.")
        if decay_scale <= 0:
            raise ValueError("decay_scale must be positive.")

        n = base_adjacency.shape[0]
        identity = np.eye(n, dtype=float)
        schedule = np.zeros((steps, n, n), dtype=float)

        if decay_exponent == 0:
            for t in range(steps):
                schedule[t, :, :] = base_adjacency
            return schedule

        for t in range(steps):
            lam_t = decay_scale / ((t + 1) ** decay_exponent)
            lam_t = float(np.clip(lam_t, min_mixing, 1.0))
            adjacency_t = (1.0 - lam_t) * identity + lam_t * base_adjacency   # TAKE A LOOK AT THIS IN CASE OF a_ii HAS TO DECAY ALSO
            row_sums = adjacency_t.sum(axis=1, keepdims=True)
            if np.any(row_sums <= 0):
                bad_rows = np.where(row_sums.ravel() <= 0)[0]
                raise ValueError(
                    "Time-varying adjacency has zero-sum rows after topology constraints: "
                    f"{bad_rows.tolist()}."
                )
            schedule[t, :, :] = adjacency_t / row_sums

        stubborn_indices = np.asarray(stubborn_indices, dtype=int)
        if stubborn_indices.size > 0:
            schedule[:, stubborn_indices, :] = 0
            schedule[:, stubborn_indices, stubborn_indices] = 1

        return schedule

    def initialize_beliefs(self, n_agents, n_states):
        """Initialize all agents with uniform priors over states."""

        return np.ones((n_agents, n_states), dtype=float) / n_states

    def apply_stubborn_beliefs(self, initial_beliefs, stubborn_indices, true_theta, stubborn_bias, rng):
        """Overwrite stubborn agents with biased priors toward non-true states.

        Each stubborn agent gets an initial `stubborn_bias` random wrong state and assign the left possible value spread through the rest states
        """

        if stubborn_bias is None or len(stubborn_indices) == 0:
            return initial_beliefs

        n_states = initial_beliefs.shape[1]
        states = np.arange(n_states)
        wrong_states = np.delete(states, true_theta)

        initial_beliefs[stubborn_indices, :] = (1.0 - stubborn_bias) / (n_states - 1)
        wrong_state_choices = rng.choice(wrong_states, size=len(stubborn_indices))
        initial_beliefs[stubborn_indices, wrong_state_choices] = stubborn_bias

        return initial_beliefs

    def build_experiment(
        self,
        n_agents=22,
        n_states=3,
        n_signals=3,
        true_theta=0,
        steps=1000,
        informative_ratio=1.0,
        stubborn_ratio=0.0,
        adjacency_mean=0.5,
        adjacency_std=0.2,
        informative_bias=0.75,
        normal_arrival_prob=1.0,
        informative_arrival_prob=1.0,
        stubborn_arrival_prob=0.0,
        decay_exponent=0.8,
        decay_scale=1.0,
        min_mixing=1e-6,
        topology_name="complete",
        stubborn_bias=None,
        random_seed=1,
    ):
        """Assemble the complete experiment configuration dictionary.

        This orchestrates validation, RNG setup, partitions, adjacency
        construction (static or scheduled), likelihood generation, arrivals,
        initial beliefs, and metadata used by the simulation/visualization flow.
        """

        if n_states < 2:
            raise ValueError("n_states must be at least 2.")
        if n_signals < n_states:
            raise ValueError("n_signals must be at least n_states.")
        if true_theta < 0 or true_theta >= n_states:
            raise ValueError(f"true_theta must be in [0, {n_states - 1}].")

        seed = None if random_seed is None else int(random_seed)
        rng = np.random.default_rng(seed)

        topology_matrix = build_topology_matrix(
            n_agents=n_agents,
            topology_name=topology_name,
            rng=rng,
        )
        topology_matrix = self._validate_topology_matrix(topology_matrix, n_agents)

        informative_indices, stubborn_indices, _ = self.compute_agent_partitions(
            n_agents=n_agents,
            informative_ratio=informative_ratio,
            stubborn_ratio=stubborn_ratio,
        )

        base_adjacency = self.build_positive_base_adjacency(
            n_agents,
            rng=rng,
            topology_matrix=topology_matrix,
            adjacency_mean=adjacency_mean,
            adjacency_std=adjacency_std,
            stubborn_indices=stubborn_indices,
        )

        adjacency = base_adjacency
        adjacency_schedule = None
        if self.time_varying_adjacency:
            adjacency_schedule = self.build_time_varying_adjacency(
                base_adjacency,
                topology_matrix=topology_matrix,
                steps=int(steps),
                decay_exponent=decay_exponent,
                decay_scale=decay_scale,
                min_mixing=min_mixing,
                stubborn_indices=stubborn_indices,
            )
            adjacency = adjacency_schedule[0]

        likelihoods = self.generate_likelihoods(
            n_agents,
            n_states,
            n_signals,
            true_theta,
            informative_indices,
            rng,
            informative_bias,
        )

        arrival_probs = np.ones(n_agents) * normal_arrival_prob
        arrival_probs[informative_indices] = informative_arrival_prob
        arrival_probs[stubborn_indices] = stubborn_arrival_prob

        initial_beliefs = self.initialize_beliefs(n_agents, n_states)
        initial_beliefs = self.apply_stubborn_beliefs(
            initial_beliefs,
            stubborn_indices,
            true_theta,
            stubborn_bias,
            rng,
        )

        # Store original build kwargs so run_benchmark can reconstruct variants.
        build_kwargs = dict(
            n_agents=int(n_agents),
            n_states=int(n_states),
            n_signals=int(n_signals),
            true_theta=int(true_theta),
            steps=int(steps),
            informative_ratio=float(informative_ratio),
            stubborn_ratio=float(stubborn_ratio),
            adjacency_mean=float(adjacency_mean),
            adjacency_std=float(adjacency_std),
            informative_bias=float(informative_bias),
            normal_arrival_prob=float(normal_arrival_prob),
            informative_arrival_prob=float(informative_arrival_prob),
            stubborn_arrival_prob=float(stubborn_arrival_prob),
            decay_exponent=float(decay_exponent),
            decay_scale=float(decay_scale),
            min_mixing=float(min_mixing),
            topology_name=topology_name,
            stubborn_bias=float(stubborn_bias) if stubborn_bias is not None else None,
            random_seed=seed,
        )

        config = {
            "name": self.name,
            "output_prefix": "belief",
            "n_states": int(n_states),
            "true_theta": int(true_theta),
            "steps": int(steps),
            "adjacency": adjacency,
            "topology_name": topology_name,
            "topology_matrix": topology_matrix,
            "likelihoods": likelihoods,
            "arrival_probs": arrival_probs,
            "informative_indices": informative_indices,
            "stubborn_indices": stubborn_indices,
            "initial_beliefs": initial_beliefs,
            "track_history": True,
            "animation_layout": "circular",
            "animation_fps": 15,
            "random_seed": seed,
            "build_kwargs": build_kwargs,
        }

        if adjacency_schedule is not None:
            config["adjacency_schedule"] = adjacency_schedule
            config["decay_exponent"] = float(decay_exponent)
            config["decay_scale"] = float(decay_scale)
            config["min_mixing"] = float(min_mixing)

        return config

    def run_experiment_from_config(self, config):
        random_seed = config.get("random_seed")
        previous_state = None
        if random_seed is not None:
            previous_state = np.random.get_state()
            np.random.seed(int(random_seed))

        model = SparseModel(
            config["adjacency"],
            config["n_states"],
            config["true_theta"],
            initial_beliefs=config["initial_beliefs"],
            adjacency_schedule=config.get("adjacency_schedule"),
        )
        signal_source_states = config.get("signal_source_states")
        if signal_source_states is not None:
            model.signal_source_states = np.asarray(signal_source_states, dtype=int)
        signal_distribution = SignalDistribution(config["likelihoods"])
        arrival_process = BernoulliArrival(config["arrival_probs"])
        learning_rule = LogLinearRule()

        rng = np.random.default_rng(config["random_seed"])

        try:
            simulation = Simulation(model, learning_rule, arrival_process, signal_distribution)
            history = simulation.run(config["steps"], rng, track_history=True)
            history_np = np.array(history)
        finally:
            if previous_state is not None:
                np.random.set_state(previous_state)

        informative_indices = np.array(config.get("informative_indices", []), dtype=int)
        stubborn_indices = np.array(config.get("stubborn_indices", []), dtype=int)
        all_indices = np.arange(model.n_agents)
        normal_indices = np.setdiff1d(all_indices, np.union1d(informative_indices, stubborn_indices))

        groups = {
            "Informative": informative_indices,
            "Stubborn": stubborn_indices,
            "Normal": normal_indices,
        }

        return history_np, groups

    # ------------------------------------------------------------------
    # Convergence metrics
    # ------------------------------------------------------------------

    @staticmethod
    def compute_convergence_metrics(history_np, groups, true_theta, threshold=CONVERGENCE_THRESHOLD):
        """Compute per-group convergence metrics from a simulation history.

        Args:
            history_np: ndarray, shape (steps+1, n_agents, n_states).
            groups: dict mapping group name -> agent index array.
            true_theta: int, index of the true state.
            threshold: float, belief level considered "converged".

        Returns:
            dict with keys "<Group>_mean_final", "<Group>_std_final",
                          "<Group>_fraction_converged",
                          "<Group>_convergence_step" (first step >= threshold, -1 if never).
        """
        metrics = {}
        for group_name, indices in groups.items():
            if len(indices) == 0:
                metrics[f"{group_name}_mean_final"] = float("nan")
                metrics[f"{group_name}_std_final"] = float("nan")
                metrics[f"{group_name}_fraction_converged"] = float("nan")
                metrics[f"{group_name}_convergence_step"] = -1
                continue

            # history_np shape: (T+1, n_agents, n_states)
            group_history = history_np[:, indices, true_theta]  # (T+1, n_group)
            final_beliefs = group_history[-1]  # (n_group,)
            mean_over_time = group_history.mean(axis=1)  # (T+1,)

            converged_steps = np.where(mean_over_time >= threshold)[0]
            convergence_step = int(converged_steps[0]) if len(converged_steps) > 0 else -1

            metrics[f"{group_name}_mean_final"] = float(np.mean(final_beliefs))
            metrics[f"{group_name}_std_final"] = float(np.std(final_beliefs))
            metrics[f"{group_name}_fraction_converged"] = float(np.mean(final_beliefs >= threshold))
            metrics[f"{group_name}_convergence_step"] = convergence_step

        return metrics

    # ------------------------------------------------------------------
    # Benchmark sweep
    # ------------------------------------------------------------------

    def run_benchmark(
        self,
        config,
        param_names,
        n_seeds=10,
        param_specs=None,
        seed_start=0,
    ):
        """Sweep selected parameters over configurable ranges across multiple seeds.

        For each combination of parameter values (1 or 2 parameters), the
        experiment is re-built from scratch using the original ``build_kwargs``
        stored inside *config*.  The selected parameters are overridden to span
        a linearly-spaced grid defined by ``param_specs``.  Each grid point is
        evaluated on ``n_seeds`` independent random seeds starting from ``seed_start``.

        Metrics computed per run:
            * mean / std of the final-step belief in the true state (per group).
            * fraction of agents whose final belief ≥ CONVERGENCE_THRESHOLD.
            * first time-step at which the group-mean belief ≥ threshold (-1 if never).

        Args:
            config: dict returned by ``build_experiment``, must contain ``build_kwargs``.
            param_names: list of 1 or 2 parameter name strings.
            n_seeds: int, number of independent seeds per grid point.
            param_specs: dict mapping each param name to a (lo, hi, n_points) tuple.
                         Falls back to PARAM_RANGES bounds with n_points=10 if not provided.
            seed_start: int, first seed value (seeds run from seed_start to seed_start+n_seeds-1).

        Returns:
            pd.DataFrame with one row per (parameter combination, seed) and columns
            for each metric.
        """
        if not param_names:
            raise ValueError("Select at least one parameter to benchmark.")
        if len(param_names) > 2:
            raise ValueError("At most 2 parameters can be benchmarked simultaneously.")

        build_kwargs = dict(config.get("build_kwargs", {}))
        if not build_kwargs:
            raise ValueError("config does not contain 'build_kwargs'. Re-run build_experiment.")

        if param_specs is None:
            param_specs = {}

        # Build per-parameter grids from per-param specs, falling back to PARAM_RANGES.
        grids = {}
        for pname in param_names:
            if pname not in PARAM_RANGES:
                raise ValueError(f"Unknown benchmark parameter: '{pname}'. Available: {list(PARAM_RANGES)}")
            spec = param_specs.get(pname)
            if spec is not None:
                lo, hi, n_pts = spec
            else:
                lo, hi = PARAM_RANGES[pname]
                n_pts = 10
            values = np.linspace(lo, hi, int(n_pts))
            if pname in INTEGER_PARAMS:
                values = np.unique(np.round(values).astype(int))
            grids[pname] = values

        # Cartesian product of parameter values.
        param_keys = list(grids.keys())
        param_grid = list(itertools.product(*[grids[k] for k in param_keys]))

        seeds = list(range(seed_start, seed_start + n_seeds))
        rows = []

        for param_vals in param_grid:
            override = dict(zip(param_keys, param_vals))

            # Enforce the constraint informative_ratio + stubborn_ratio <= 1.
            test_kwargs = {**build_kwargs, **override}
            if test_kwargs.get("informative_ratio", 0) + test_kwargs.get("stubborn_ratio", 0) > 1.0:
                # Skip invalid combinations silently.
                for seed in seeds:
                    row = dict(override)
                    row["seed"] = seed
                    for group in ("Normal", "Informative", "Stubborn"):
                        for suffix in ("mean_final", "std_final", "fraction_converged", "convergence_step"):
                            row[f"{group}_{suffix}"] = float("nan")
                    rows.append(row)
                continue

            for seed in seeds:
                new_kwargs = {**build_kwargs, **override, "random_seed": seed}
                try:
                    new_config = self.build_experiment(**new_kwargs)
                    history_np, groups = self.run_experiment_from_config(new_config)
                    metrics = self.compute_convergence_metrics(
                        history_np, groups, new_config["true_theta"]
                    )
                except Exception:
                    metrics = {}

                row = dict(override)
                row["seed"] = seed
                row.update(metrics)
                rows.append(row)

        return pd.DataFrame(rows)


def build_experiment(**kwargs):
    """Convenience module-level entrypoint using the baseline class implementation."""

    return BaselineLogLinearExperiment().build_experiment(**kwargs)
